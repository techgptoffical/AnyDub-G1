"""Explicit four-line audition on a user-confirmed billing-disabled Google project. No game input."""
import argparse
import base64
import json
import os
from pathlib import Path
import re
import time
import urllib.error
import urllib.request
import wave

MODEL="gemini-3.8-flash-tts"
LINES=[
    ("Kore","Urgent warning, spoken quickly to a close friend","नीचे झुको! वो हमें देख लेंगे।"),
    ("Charon","Quietly reassure a frightened friend","डरो मत। मैं यहीं हूँ, तुम्हारे साथ।"),
    ("Aoede","Dry disbelief, with a small sarcastic pause","अच्छा, तो यही था तुम्हारा शानदार प्लान?"),
    ("Puck","Clear mission instructions, emphasize the time","मीरा, सात बजे पुल के पास मिलना। दूसरा रास्ता बंद है।")
]

def google_key():
    # Allow a rotated user variable to take effect in an already-running desktop session.
    if os.name=="nt":
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER,"Environment") as reg:
                val,_=winreg.QueryValueEx(reg,"GOOGLE_API_KEY")
                if val:
                    return val.strip()
        except OSError:
            pass
    return os.environ.get("GOOGLE_API_KEY","").strip()

def call(path,key,body=None):
    req=urllib.request.Request("https://generativelanguage.googleapis.com/v1beta/"+path,
                               data=json.dumps(body).encode() if body else None,
                               headers={"x-goog-api-key":key,"Content-Type":"application/json"})
    try:
        with urllib.request.urlopen(req,timeout=75) as res:
            return json.load(res)
    except urllib.error.HTTPError as ex:
        try:
            error=json.loads(ex.read())["error"]
            detail=str(error.get("message","")).replace(key,"[redacted]")[:450]
        except (ValueError,KeyError):
            detail="Provider rejected the request"
        raise RuntimeError(f"Google returned HTTP {ex.code}. {detail}") from None

def run(out,model=None,key=None):
    key=key or google_key()
    if not key:
        raise RuntimeError("No GOOGLE_API_KEY configured")
    out.mkdir(parents=True,exist_ok=True)
    record=out/"cloud.json"
    try:
        visible={m["name"].removeprefix("models/") for m in call("models?pageSize=1000",key).get("models",[])}
        model=next((m for m in (model or MODEL,"gemini-3.1-flash-tts-preview","gemini-2.5-flash-preview-tts") if m in visible),None)
        if model is None:
            raise RuntimeError("The project lists no supported free-tier voice candidate")
    except Exception as ex:
        if not record.exists():
            record.write_text(json.dumps({"status":str(ex),"completed":[]},indent=2))
        raise
    log=json.loads(record.read_text()) if record.exists() else {"model":model,"completed":[],"status":"checking access"}
    if log.get("model",model)!=model:
        raise ValueError("Use a new output directory for a different model")
    log["model"]=model
    try:
        call("models/"+model,key)
        for i,(voice,direction,line) in enumerate(LINES):
            path=out/f"cloud-{i+1}.wav"
            if any(row["file"]==path.name for row in log["completed"]):
                continue
            start=time.perf_counter()
            data=call("models/"+model+":generateContent",key,
                      {"contents":[{"parts":[{"text":f"Perform the following Hindi film dialogue. Direction: {direction}. Speak only this line:\n{line}"}]}],
                       "generationConfig":{"responseModalities":["AUDIO"],"speechConfig":{"voiceConfig":{"prebuiltVoiceConfig":{"voiceName":voice}}}}})
            parts=data["candidates"][0]["content"]["parts"]
            clips=[p["inlineData"] for p in parts if p.get("inlineData",{}).get("mimeType","").startswith("audio/")]
            if not clips:
                raise RuntimeError("Provider returned no audio")
            rate_match=re.search(r"rate=(\d+)",clips[0]["mimeType"])
            rate=int(rate_match[1]) if rate_match else 24000
            pcm=b"".join(base64.b64decode(clip["data"],validate=True) for clip in clips)
            if len(pcm)<256 or len(pcm)%2 or "L16" not in clips[0]["mimeType"].upper() and "PCM" not in clips[0]["mimeType"].upper():
                raise ValueError("Unexpected provider PCM format")
            with wave.open(str(path),"wb") as f:
                f.setparams((1,2,rate,0,"NONE",""))
                f.writeframes(pcm)
            log["completed"].append(dict(file=path.name,voice=voice,scene=i+1,seconds=len(pcm)/(2*rate),
                                         full_response_ms=(time.perf_counter()-start)*1000))
            record.write_text(json.dumps(log,indent=2))
        log["status"]="four lines generated"
    except Exception as ex:
        log["status"]=str(ex)
        raise
    finally:
        record.write_text(json.dumps(log,indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    p.add_argument("--confirmed-free-project",action="store_true",required=True)
    p.add_argument("--prompt-for-key",action="store_true")
    a=p.parse_args()
    import getpass
    run(a.output,key=getpass.getpass("Google credential (hidden): ") if a.prompt_for_key else None)

