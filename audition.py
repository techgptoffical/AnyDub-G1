"""Generate a blinded local Hindi listening panel and machine measurements."""
import argparse
import csv
import html
import json
from pathlib import Path
import random
import time
import numpy as np
import psutil
import soundfile as sf
from voices import Kokoro, Piper, level

SCENES = [
    ("Urgent warning", "नीचे झुको! वो हमें देख लेंगे।"),
    ("Quiet reassurance", "डरो मत। मैं यहीं हूँ, तुम्हारे साथ।"),
    ("Dry disbelief", "अच्छा, तो यही था तुम्हारा शानदार प्लान?"),
    ("Mission detail", "मीरा, सात बजे पुल के पास मिलना। दूसरा रास्ता बंद है।"),
]
# Entry point runs in a separate process from LiveDub. No audition input enters game inference.
def audition(out, seed):
    out.mkdir(parents=True, exist_ok=False)
    rng = random.Random(seed)
    rows, loads = [], {}
    panel = {i: [] for i in range(len(SCENES))}
    for cls in (Kokoro, Piper):
        start = time.perf_counter()
        model = cls(threads=2)
        loads[cls.__name__] = time.perf_counter() - start
        for i, (_, line) in enumerate(SCENES):
            # Compare both candidates in the same register per row, and exercise each Kokoro identity.
            voice = (("hf_alpha", "hm_omega", "hf_beta", "hm_psi") if cls is Kokoro else
                     ("priyamvada", "pratham", "priyamvada", "pratham"))[i]
            for repeat in range(3):
                t0 = time.perf_counter()
                audio_parts = []
                for chunk in model.chunks(line, voice):
                    if not audio_parts:
                        first = time.perf_counter() - t0
                    audio_parts.append(chunk)
                elapsed = time.perf_counter() - t0
                y = level(np.concatenate(audio_parts))
                seconds = len(y) / model.rate
                row = dict(engine=cls.__name__, voice=voice, prompt=i+1, repeat=repeat, seconds=seconds,
                           first_chunk_ms=1000*first, synthesis_ms=1000*elapsed, rtf=elapsed/seconds,
                           rss_mib=psutil.Process().memory_info().rss / 2**20)
                if repeat == 0:
                    label = f"{rng.getrandbits(48):012x}"
                    row["file"] = f"{label}.wav"
                    panel[i].append(row["file"])
                    sf.write(out / row["file"], y, model.rate, subtype="PCM_16")
                rows.append(row)
        del model
    (out / "measurements.json").write_text(json.dumps({"model_load_seconds":loads, "samples":rows}, indent=2))
    body = ['<!doctype html><meta charset="utf-8"><title>Hindi voice listening test</title>',
            '<style>body{font:18px system-ui;max-width:52rem;margin:3rem auto;padding:0 1rem}audio{width:100%}section{padding:1rem 0;border-top:1px solid #aaa}label{display:block}h2{font-size:1.2rem}</style>',
            '<h1>Hindi voice listening test</h1><p>Use the same headphones and volume. Rate each clip from 1 to 5 for pronunciation, naturalness and fit with the intended delivery. Mark any wrong or missing words. Record your preference before opening measurements.json.</p>']
    with (out / "ballot.csv").open("w", newline="", encoding="utf-8-sig") as f:
        sheet = csv.writer(f)
        sheet.writerow(["scene","clip","file","pronunciation_1_5","naturalness_1_5","delivery_1_5","notes"])
        for i, (intent, line) in enumerate(SCENES):
            rng.shuffle(panel[i])
            body.append(f"<section><h2>{html.escape(intent)}</h2><p lang='hi'>{html.escape(line)}</p>")
            for name, audio in zip(("A", "B"), panel[i]):
                body.append(f'<label>Clip {name}<audio controls preload="none" src="{audio}"></audio></label>')
                sheet.writerow([intent, name, audio,"","","",""])
            body.append("</section>")
    (out / "listen.html").write_text("\n".join(body), encoding="utf-8")
    for engine in loads:
        data = [r for r in rows if r["engine"] == engine and r["repeat"] > 0]
        print(engine, "warm p50 first chunk ms", round(float(np.median([r["first_chunk_ms"] for r in data]))),
              "median RTF", round(float(np.median([r["rtf"] for r in data])),3), flush=True)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, default=125)
    a = p.parse_args()
    audition(a.output, a.seed)

