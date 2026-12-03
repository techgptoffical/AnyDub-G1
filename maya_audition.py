"""Maya 2 Native (Apache-2.0) local GPU audition. Run with .venv-gpu.

Measures what the engine would see: time from request to first PCM chunk, real-time factor, and
global VRAM. Writes every first take for the blind listening panel. Built-in voices only.
"""
import argparse
import json
from pathlib import Path
import subprocess
import time

import numpy as np
import soundfile as sf

from scenes import SCENES

# Distinct built-in Hindi-capable Maya voices per scene; best-effort tags documented in the Maya model card.
MAYA_VOICE = {"urgent-warning": "Shaunak", "reassurance": "Ritvik", "sarcasm": "Ishwari", "mission": "Akshat",
              "anger": "Vasant", "fear": "Vrinda", "grief": "Abhay", "joy": "Charvi"}
MAYA_TAG = {"whisper": "[whispers] ", "sad": "[sad] ", "happy": "[excited] "}


def vram():
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True)
    return int(out.splitlines()[0])


def run(out, capacity, repeats):
    import torch
    from maya3 import Maya3TTS
    out.mkdir(parents=True, exist_ok=False)
    result = dict(model="maya-research/maya2-native", torch=torch.__version__, capacity=capacity,
                  baseline_vram_mib=vram(), samples=[])
    t0 = time.perf_counter()
    try:
        tts = Maya3TTS.from_pretrained("maya-research/maya2-native", max_seats=1, capacity=capacity)
        result["load_seconds"] = time.perf_counter() - t0
        result["loaded_vram_mib"] = vram()
        list(tts.stream("नमस्ते, ये एक वार्म-अप लाइन है।", lang="hi", voice="Ritvik"))  # warm graphs, excluded
        for scene, intent, gender, emotion, text in SCENES:
            voice = MAYA_VOICE[scene]
            text = MAYA_TAG.get(emotion, "") + text
            for take in range(repeats):
                start = time.perf_counter()
                first = None
                chunks = []
                info = {}
                for pcm in tts.stream(text, lang="hi", voice=voice, normalize=True, info=info, seed=11 + take):
                    if first is None:
                        first = time.perf_counter() - start
                    chunks.append(pcm)
                elapsed = time.perf_counter() - start
                y = np.concatenate(chunks).astype(np.float32) / 32767
                row = dict(scene=scene, intent=intent, text=text, voice=voice, take=take, seconds=len(y) / 24000,
                           first_chunk_ms=1000 * first, full_ms=1000 * elapsed, rtf=elapsed / (len(y) / 24000),
                           engine_ttfa_s=info.get("ttfa_s"), stop=info.get("reason"), vram_mib=vram())
                if take == 0:
                    row["file"] = f"maya-{scene}.wav"
                    sf.write(out / row["file"], y, 24000, subtype="PCM_16")
                result["samples"].append(row)
                print(scene, voice, take, "first", round(row["first_chunk_ms"]), "ms RTF", round(row["rtf"], 3), flush=True)
        result["peak_vram_mib"] = max(s["vram_mib"] for s in result["samples"])
        tts.close()
    except Exception as ex:
        result["failure"] = repr(ex)
        raise
    finally:
        (out / "measurements.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--capacity", type=int, default=1024)
    p.add_argument("--repeats", type=int, default=3)
    a = p.parse_args()
    run(a.output, a.capacity, a.repeats)
