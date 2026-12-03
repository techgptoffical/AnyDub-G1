"""Build a blinded listening panel from audition directories that share scenes.py scene ids.

Usage: panel.py OUT --source NAME=DIR [--source ...] [--kokoro]
Each DIR holds measurements.json with samples[{scene, take, file}]. Clip labels are shuffled per scene;
the key is written to key.json, which the listener must not open before filling ballot.csv.
"""
import argparse
import csv
import html
import json
from pathlib import Path
import random
import shutil

import numpy as np
import soundfile as sf

from scenes import SCENES

KOKORO_VOICE = {"male": ("hm_omega", "hm_psi"), "female": ("hf_alpha", "hf_beta")}


def kokoro(out):
    from voices import Kokoro
    tts = Kokoro(threads=2)
    used = {"male": 0, "female": 0}
    rows = []
    for scene, _, gender, _, text in SCENES:
        voice = KOKORO_VOICE[gender][used[gender] % 2]
        used[gender] += 1
        y = np.concatenate(list(tts.chunks(text, voice)))
        y = y * min(1, 0.9 / max(1e-4, float(np.max(np.abs(y)))))
        file = f"kokoro-{scene}.wav"
        sf.write(out / file, y, tts.rate, subtype="PCM_16")
        rows.append(dict(scene=scene, take=0, file=file, voice=voice))
    (out / "measurements.json").write_text(json.dumps({"model": Kokoro.version, "samples": rows}, indent=2))


def build(out, sources, seed=2026):
    out.mkdir(parents=True, exist_ok=False)
    rng = random.Random(seed)
    clips = {s[0]: [] for s in SCENES}
    for name, folder in sources:
        data = json.loads((folder / "measurements.json").read_text(encoding="utf-8"))
        for row in data["samples"]:
            if row.get("take", 0) == 0 and row.get("file") and row["scene"] in clips:
                clips[row["scene"]].append((name, folder / row["file"]))
    key, body = {}, ['<!doctype html><meta charset="utf-8"><title>AnyDub G-1 blind voice panel</title>',
        "<style>body{font:17px system-ui;max-width:56rem;margin:2rem auto;padding:0 1rem}audio{width:100%}"
        "section{border-top:1px solid #999;padding:.8rem 0}h2{font-size:1.1rem}</style>",
        "<h1>AnyDub G-1 — blind Hindi voice panel</h1><p>Same headphones, same volume. For each clip rate 1–5 in "
        "ballot.csv: <b>pronunciation</b>, <b>naturalness</b>, <b>emotion matches the direction</b>, and "
        "<b>sounds like a professional dub artist</b>. Note missing or wrong words. Do not open key.json first.</p>"]
    with (out / "ballot.csv").open("w", newline="", encoding="utf-8-sig") as f:
        sheet = csv.writer(f)
        sheet.writerow(["scene", "clip", "pronunciation_1_5", "naturalness_1_5", "emotion_1_5", "dub_artist_1_5", "notes"])
        for scene, intent, gender, emotion, text in SCENES:
            items = clips[scene]
            rng.shuffle(items)
            body.append(f"<section><h2>{html.escape(intent)}</h2><p lang='hi'>{html.escape(text)}</p>")
            for label, (name, path) in zip("ABCDEF", items):
                dest = f"{scene}-{label}.wav"
                shutil.copyfile(path, out / dest)
                key[dest] = name
                body.append(f'<label>Clip {label}<audio controls preload="none" src="{dest}"></audio></label>')
                sheet.writerow([scene, label, "", "", "", "", ""])
            body.append("</section>")
    (out / "listen.html").write_text("\n".join(body), encoding="utf-8")
    (out / "key.json").write_text(json.dumps(key, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--source", action="append", default=[], help="name=dir")
    p.add_argument("--kokoro", type=Path, help="generate a Kokoro baseline into this dir first")
    a = p.parse_args()
    sources = [(n, Path(d)) for n, d in (s.split("=", 1) for s in a.source)]
    if a.kokoro:
        a.kokoro.mkdir(parents=True, exist_ok=False)
        kokoro(a.kokoro)
        sources.append(("kokoro", a.kokoro))
    build(a.output, sources)
