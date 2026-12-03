"""Time progressive neural codec output from four Veena presets on the local GPU."""
import argparse
import json
import subprocess
import time
from pathlib import Path
import numpy as np
import soundfile as sf
from audition import SCENES
from veena import Veena, server
from voices import level


def gpu_memory():
    cmd=["nvidia-smi","--query-gpu=memory.used","--format=csv,noheader,nounits"]
    return int(subprocess.check_output(cmd,text=True,timeout=5).splitlines()[0])

def audition(out):
    out.mkdir(parents=True,exist_ok=False)
    result=dict(model=Veena.version,baseline_global_vram_mib=gpu_memory(),samples=[])
    t0=time.perf_counter()
    try:
        with server(out/"backend.log") as url:
            voice=Veena(url)
            result["startup_seconds"]=time.perf_counter()-t0
            result["loaded_global_vram_mib"]=gpu_memory()
            for i,(_,line) in enumerate(SCENES):
                start=time.perf_counter()
                chunks=[]
                first=None
                gap=[]
                for chunk in voice.chunks(line,voice.voices[i]):
                    now=time.perf_counter()
                    if first is None:
                        first=now-start
                    gap.append((now-start,len(chunk)))
                    chunks.append(chunk)
                elapsed=time.perf_counter()-start
                y=level(np.concatenate(chunks))
                file=f"scene-{i+1}.wav"
                sf.write(out/file,y,voice.rate)
                sec=len(y)/voice.rate
                row=dict(scene=i+1,preset=voice.voices[i],file=file,seconds=sec,rtf=elapsed/sec,
                         first_chunk_ms=1000*first,full_ms=1000*elapsed,chunks=gap,global_vram_mib=gpu_memory())
                result["samples"].append(row)
                print(i+1,"first chunk",round(first*1000),"ms; RTF",round(elapsed/sec,2),flush=True)
    except Exception as ex:
        result["failure"]=str(ex)
        raise
    finally:
        (out/"measurements.json").write_text(json.dumps(result,indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    audition(p.parse_args().output)

