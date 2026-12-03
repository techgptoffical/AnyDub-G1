"""Veena / svara-TTS audition on the shared scenes over the localhost llama.cpp CUDA server."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import soundfile as sf

from fetch_models import ASSETS
from gpu_audition import gpu_memory
from scenes import SCENES
from veena import Svara, Veena, server

SVARA_TAGS = {"fear": "<fear>", "anger": "<anger>", "sad": "<sad>", "happy": "<happy>", "whisper": "<fear>"}
VEENA_VOICE = {"male": ("agastya", "vinaya"), "female": ("kavya", "maitri")}


def run(engine, out, repeats):
    out.mkdir(parents=True, exist_ok=False)
    cls, model = (Svara, ASSETS / "svara/model.gguf") if engine == "svara" else (Veena, ASSETS / "veena/model.gguf")
    result = dict(model=cls.version, baseline_vram_mib=gpu_memory(), samples=[])
    t0 = time.perf_counter()
    try:
        with server(out / "backend.log", model) as url:
            voice = cls(url)
            result["startup_seconds"] = time.perf_counter() - t0
            result["loaded_vram_mib"] = gpu_memory()
            list(voice.chunks("नमस्ते।", voice.voices[0]))  # warm-up, excluded
            used = {"male": 0, "female": 0}
            for scene, intent, gender, emotion, text in SCENES:
                if engine == "svara":
                    name = "Hindi (Male)" if gender == "male" else "Hindi (Female)"
                    line = text + (" " + SVARA_TAGS[emotion] if emotion in SVARA_TAGS else "")
                else:
                    name = VEENA_VOICE[gender][used[gender] % 2]
                    used[gender] += 1
                    line = text
                for take in range(repeats):
                    start = time.perf_counter()
                    first, chunks = None, []
                    for chunk in voice.chunks(line, name):
                        if first is None:
                            first = time.perf_counter() - start
                        chunks.append(chunk)
                    elapsed = time.perf_counter() - start
                    y = np.concatenate(chunks)
                    sec = len(y) / voice.rate
                    row = dict(scene=scene, voice=name, text=line, take=take, seconds=sec, first_chunk_ms=1000 * first,
                               full_ms=1000 * elapsed, rtf=elapsed / sec, vram_mib=gpu_memory())
                    if take == 0:
                        row["file"] = f"{engine}-{scene}.wav"
                        peak = float(np.max(np.abs(y))) or 1
                        sf.write(out / row["file"], y * min(1, 0.9 / peak), voice.rate, subtype="PCM_16")
                    result["samples"].append(row)
                    print(engine, scene, take, round(1000 * first), "ms RTF", round(elapsed / sec, 2), flush=True)
    except Exception as ex:
        result["failure"] = repr(ex)
        raise
    finally:
        (out / "measurements.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("engine", choices=("veena", "svara"))
    p.add_argument("output", type=Path)
    p.add_argument("--repeats", type=int, default=3)
    a = p.parse_args()
    run(a.engine, a.output, a.repeats)
