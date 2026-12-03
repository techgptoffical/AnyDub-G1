"""Opt-in GPU benchmark of Veena's four built-in voices. Owns a localhost llama.cpp process."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import socket
import subprocess
import time
import urllib.error
import urllib.request

import numpy as np
from fetch_models import ASSETS, CINEMATIC_ROOT
from voices import cpu_session


def server_binary():
    if os.getenv("LIVEDUB_LLAMA_SERVER"):
        return Path(os.environ["LIVEDUB_LLAMA_SERVER"])
    # Pinned official upstream build (CUDA 13.5, native Blackwell sm_120). LM Studio's bundled CUDA 12
    # backend produced spurious cudaMalloc failures and a cuBLAS launch failure on the RTX 5060 Ti.
    pinned = CINEMATIC_ROOT/"tools/llama-b12722/llama-server.exe"
    if pinned.is_file():
        return pinned
    base = Path.home()/".lmstudio/extensions/backends"
    paths = sorted(base.glob("llama.cpp-win-x86_64-nvidia-cuda12-*/llama-server.exe"), reverse=True)
    if not paths:
        raise RuntimeError("Set LIVEDUB_LLAMA_SERVER to a CUDA-enabled llama-server.exe")
    return paths[0]


@contextmanager
def server(log, model=None, extra=(), stop=None):
    if stop is not None and stop.is_set():
        raise InterruptedError("Translator startup cancelled")
    binary = server_binary()
    env = os.environ.copy()
    vendor = binary.parent.parent/"vendor"
    env["PATH"] = os.pathsep.join([str(vendor/"win-llama-cuda12-vendor-v2"),str(vendor/"win-llama-cuda-vendor-v2"),env["PATH"]])
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    with log.open("wb") as f:
        proc = subprocess.Popen([str(binary),"-m",str(model or ASSETS/"veena/model.gguf"),"--host","127.0.0.1",
                                 "--port",str(port),"-ngl","99","-c","2048","-np","1","-t","2",*extra,*os.getenv("LIVEDUB_LLAMA_ARGS","").split()],
                                env=env,stdout=f,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            deadline = time.monotonic()+float(os.getenv("LIVEDUB_SERVER_TIMEOUT","400"))
            while time.monotonic()<deadline and proc.poll() is None:
                if stop is not None and stop.is_set():
                    raise InterruptedError("Translator startup cancelled")
                try:
                    with urllib.request.urlopen(url+"/health",timeout=1) as response:
                        if response.status==200:
                            break
                except OSError:
                    if stop is None:
                        time.sleep(.3)
                    elif stop.wait(.3):
                        raise InterruptedError("Translator startup cancelled")
            else:
                raise RuntimeError(f"GPU backend failed to start. See {log}")
            yield url
        finally:
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


class Veena:
    voices = ("kavya","agastya","maitri","vinaya")
    rate = 24000
    version = "veena-3a10a20-q4km-snac-f317cdf"
    sampling = dict(n_predict=1200,temperature=.4,top_p=.9,top_k=50,repeat_penalty=1.0)
    def __init__(self, url):
        self.url=url
        self.codec=cpu_session(ASSETS/"veena/snac.onnx",2)

    def post(self, path, body):
        req=urllib.request.Request(self.url+path,data=json.dumps(body).encode(),headers={"Content-Type":"application/json"})
        return urllib.request.urlopen(req,timeout=60)

    def decode(self, codes):
        grouped=np.array(codes,dtype="int64").reshape(-1,7)-128266-np.arange(7)*4096
        if grouped.min()<0 or grouped.max()>4095:
            raise ValueError("Invalid Veena codebook sequence")
        streams=[grouped[:,i].reshape(1,-1) for i in ([0],[1,4],[2,3,5,6])]
        inputs={arg.name:x.astype("int32" if arg.type=="tensor(int32)" else "int64")
                for arg,x in zip(self.codec.get_inputs(),streams,strict=True)}
        return self.codec.run(None,inputs)[0].reshape(-1)

    def prompt_ids(self, text, voice):
        with self.post("/tokenize",{"content":f"<spk_{voice}> {text}","add_special":False,"parse_special":True}) as f:
            prompt=json.load(f)["tokens"]
        return [128259,*prompt,128260,128261,128257]

    def chunks(self, text, voice):
        if voice not in self.voices:
            raise ValueError("Unknown built-in voice")
        ids=self.prompt_ids(text,voice)
        body=dict(prompt=ids,seed=42,return_tokens=True,stream=True,cache_prompt=False,**self.sampling)
        codes=[]
        emitted=0
        ended=False
        # Decode with three groups of left/right context and emit only the stable center samples.
        group_samples=2048
        with self.post("/completion",body) as response:
            for raw in response:
                if not raw.startswith(b"data:"):
                    continue
                packet=raw[5:].strip()
                if packet==b"[DONE]":
                    break
                event=json.loads(packet)
                for token in event.get("tokens",[]):
                    if token in (128258,128262):
                        ended=True
                        break
                    if token<128266 or token>=128266+7*4096:
                        raise ValueError(f"Unexpected speech token {token}")
                    codes.append(token)
                groups=len(codes)//7
                if groups-emitted>=8:
                    left=max(0,emitted-3)
                    audio=self.decode(codes[7*left:7*groups])
                    target=groups-3
                    yield audio[(emitted-left)*group_samples:(target-left)*group_samples]
                    emitted=target
                if ended or event.get("stop"):
                    ended = ended or event.get("stop_type")=="eos"
                    break
        if not ended or len(codes)<7:
            raise ValueError(f"Voice did not finish cleanly ({len(codes)} codec tokens)")
        # Reference Orpheus decoders drop a trailing partial 7-token frame at end-of-speech.
        del codes[len(codes)//7*7:]
        groups=len(codes)//7
        if groups>emitted:
            left=max(0,emitted-3)
            audio=self.decode(codes[7*left:])
            yield audio[(emitted-left)*group_samples:]



class Svara(Veena):
    """Kenpath svara-TTS v1 (Apache-2.0, Orpheus-style, same SNAC layout). Emotion tag goes at the end of the text."""
    voices = ("Hindi (Male)","Hindi (Female)")
    version = "svara-tts-v1-q4km-d3c7840"
    # Kenpath reference transport defaults (tts_engine/transports.py): Orpheus needs a repetition penalty to stop.
    sampling = dict(n_predict=2048,temperature=.75,top_p=.9,top_k=50,repeat_penalty=1.1,repeat_last_n=64)

    def prompt_ids(self, text, voice):
        with self.post("/tokenize",{"content":f"{voice}: {text}","add_special":False,"parse_special":True}) as f:
            prompt=json.load(f)["tokens"]
        # START_OF_HUMAN, <|audio|>, text, END_OF_HUMAN, <|eot_id|>, START_OF_AI, START_OF_SPEECH
        return [128259,156939,*prompt,128260,128009,128261,128257]
