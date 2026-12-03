"""Single request to Resemble AI's documented public Gradio demo, using its own preset."""
import argparse
import json
import time
import urllib.parse
import urllib.request
import wave
from pathlib import Path

HOST="https://resembleai-chatterbox-multilingual-tts-v3.hf.space"
HINDI_HOST="https://resembleai-chatterbox-multilingual-tts-hi.hf.space"
SCENES=[
    ("नीचे झुको! वो हमें देख लेंगे।",.72),
    ("डरो मत। मैं यहीं हूँ, तुम्हारे साथ।",.4),
    ("अच्छा, तो यही था तुम्हारा शानदार प्लान?",.64),
    ("मीरा, सात बजे पुल के पास मिलना। दूसरा रास्ता बंद है।",.5)
]
def audition(scene,out,hindi_specific=False):
    out.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter()
    host=HINDI_HOST if hindi_specific else HOST
    model="Hindi" if hindi_specific else "Multilingual V3"
    record=dict(provider=f"Resemble AI public Chatterbox {model} demo",scene=scene,
                endpoint=host,provider_preset=True,account="anonymous",requests=0)
    try:
        with urllib.request.urlopen(host+"/gradio_api/info",timeout=15) as response:
            info=json.load(response)["named_endpoints"]["/generate_tts_audio"]["parameters"]
        params={x["parameter_name"]:x.get("parameter_default") for x in info}
        line,emotion=SCENES[scene-1]
        params.update(text_input=line,language_id_input="hi",audio_prompt_path_input=None,
                      exaggeration_input=emotion,temperature_input=.75,seed_num_input=42,cfgw_input=.5)
        endpoint=host+"/gradio_api/call/generate_tts_audio"
        payload={"data":[params[x["parameter_name"]] for x in info]}
        req=urllib.request.Request(endpoint,data=json.dumps(payload).encode(),headers={"Content-Type":"application/json"})
        record["requests"]=1
        begin=time.perf_counter()
        with urllib.request.urlopen(req, timeout=30) as result:
            job=json.load(result)["event_id"]
        state=None
        file=None
        with urllib.request.urlopen(endpoint+"/"+urllib.parse.quote(job,safe=""),timeout=100) as events:
            for line in events:
                if time.perf_counter()-begin>180:
                    raise TimeoutError("Public demo queue exceeded three minutes")
                s=line.decode().strip()
                if s.startswith("event:"):
                    state=s[6:].strip()
                elif s.startswith("data:"):
                    data=json.loads(s[5:].strip())
                    if state=="error":
                        raise RuntimeError(f"Public demo rejected the job: {str(data)[:500]}")
                    if state=="complete":
                        file=data[0]["url"]
                        break
        if not file:
            raise ValueError("Hosted service did not produce an audio artifact")
        url=urllib.parse.urljoin(host+"/",file)
        if urllib.parse.urlsplit(url).netloc!=urllib.parse.urlsplit(host).netloc:
            raise ValueError("Unexpected Gradio output host")
        with urllib.request.urlopen(url,timeout=30) as stream:
            wav=stream.read(8*2**20+1)
        if len(wav)>8*2**20:
            raise ValueError("Unexpected output size")
        path=out/"reading.wav"
        path.write_bytes(wav)
        with wave.open(str(path)) as f:
            record.update(seconds=f.getnframes()/f.getframerate(),rate=f.getframerate())
        record.update(full_file_ms=(time.perf_counter()-begin)*1000,succeeded=True)
    except Exception as ex:
        record.update(succeeded=False,failure=str(ex))
    finally:
        record["total_ms"]=(time.perf_counter()-start)*1000
        (out/"result.json").write_text(json.dumps(record,indent=2))
    print(json.dumps(record,ensure_ascii=True))
    return record["succeeded"]

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("scene",type=int,choices=range(1,5))
    p.add_argument("output",type=Path)
    p.add_argument("--hindi-specific",action="store_true")
    a=p.parse_args()
    raise SystemExit(0 if audition(a.scene,a.output,a.hindi_specific) else 1)

