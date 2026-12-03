"""End-to-end WASAPI loopback isolation test using two independent Windows renderers."""
import argparse
import json
from pathlib import Path
import struct
import subprocess
import sys
import threading
import time
import wave
import winsound
from array import array
import math

ROOT = Path(__file__).resolve().parent

def emit(path, frequency):
    rate = 16000
    y = array("h",(int(600*math.sin(2*math.pi*frequency*i/rate)) for i in range(3*rate)))
    with wave.open(str(path),"wb") as f:
        f.setparams((1,2,rate,0,"NONE",""))
        f.writeframes(y.tobytes())

def renderer(path):
    sys.stdin.buffer.read(1)
    winsound.PlaySound(str(path),winsound.SND_FILENAME)
    time.sleep(.25)

def check(out):
    import numpy as np
    out.mkdir(parents=True,exist_ok=False)
    sources = []
    helper = None
    try:
        for hz in [440,990]:
            path = out/f"source-{hz}.wav"
            emit(path,hz)
            sources.append(subprocess.Popen([sys.executable,__file__,"--render",str(path)],stdin=subprocess.PIPE,
                                            creationflags=subprocess.CREATE_NO_WINDOW))
        helper = subprocess.Popen([str(ROOT/"capture/bin/Release/net10.0-windows/LiveDub.Capture.exe"),str(sources[0].pid)],
                                  stdout=subprocess.PIPE,stderr=subprocess.PIPE,creationflags=subprocess.CREATE_NO_WINDOW)
        ready = helper.stderr.readline().decode().strip()
        if ready != "ready":
            raise RuntimeError(ready)
        packets, flags, lag = [],[],[]
        def drain():
            while header := helper.stdout.read(16):
                n,flag,qpc = struct.unpack("<IIQ",header)
                data=helper.stdout.read(n*2)
                packets.append(data)
                flags.append(flag)
                if not flag & 4:
                    lag.append((time.perf_counter()-qpc/1e7-n/16000)*1000)
        reader = threading.Thread(target=drain)
        reader.start()
        for source in sources:
            source.stdin.write(b"x")
            source.stdin.close()
        for source in sources:
            if source.wait(timeout=8):
                raise RuntimeError("Tone renderer failed")
        helper.wait(timeout=5)
        reader.join()
        pcm = b"".join(packets)
        with wave.open(str(out/"captured.wav"),"wb") as f:
            f.setparams((1,2,16000,0,"NONE",""))
            f.writeframes(pcm)
        samples = np.frombuffer(pcm,"<i2").astype("float64")
        amplitudes = [float(2*abs(np.sum(samples*np.exp(-2j*np.pi*hz*np.arange(len(samples))/16000)))/len(samples)) for hz in (440,990)]
        separation = 20*math.log10(max(1e-8,amplitudes[0])/max(1e-8,amplitudes[1]))
        result = dict(selected_hz=440,excluded_hz=990,amplitudes=amplitudes,
                      separation_db=separation,samples=len(samples),packets=len(flags),
                      discontinuities=sum(bool(f&1) for f in flags),packet_lag_ms=np.percentile(lag,[50,95,99]).tolist(),
                      passed=bool(amplitudes[0]>50 and separation>35))
        (out/"result.json").write_text(json.dumps(result,indent=2))
        print(json.dumps(result))
        return result["passed"]
    finally:
        for p in [*sources,helper]:
            if p and p.poll() is None:
                p.terminate()
                p.wait()

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--render",type=Path)
    p.add_argument("--output",type=Path)
    args=p.parse_args()
    if args.render:
        renderer(args.render)
    else:
        raise SystemExit(0 if check(args.output) else 1)

