"""Objective voice-regression gate: transcribe generated Hindi clips back with faster-whisper and score the
character error rate (CER) against the script, so a faster or smaller voice configuration cannot silently drop
or garble words. This is NOT a naturalness or acting score: the human listening panel stays mandatory.

  voice_intelligibility.py DIR [DIR ...] [--model small]
Each DIR holds measurements.json (maya_audition.py format: samples with text, file, take 0).
Model weights download once to D:\\AnyDub-G1-models\\whisper.
"""
import argparse
import json
import re
import statistics
from pathlib import Path

MODEL_ROOT = Path(r"D:\AnyDub-G1-models\whisper")


def normalise(text):
    text = re.sub(r"\[[^\]]*\]", " ", text)             # emotion tags are not spoken
    text = re.sub(r"[^\u0900-\u097F0-9\s]", " ", text)  # Devanagari letters/marks and digits only
    text = text.replace("\u093c", "")                    # nukta: ASR often omits it (ज़/ज), not a word error
    return " ".join(text.split())


def cer(ref, hyp):
    ref, hyp = ref.replace(" ", ""), hyp.replace(" ", "")
    prev = list(range(len(hyp) + 1))
    for i, a in enumerate(ref, 1):
        cur = [i]
        for j, b in enumerate(hyp, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + (a != b)))
        prev = cur
    return prev[-1] / max(1, len(ref))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dirs", nargs="+", type=Path)
    # large-v3-turbo: small's Hindi spelling noise (17 % CER on reference audio) hid real differences; turbo reads 8 %.
    p.add_argument("--model", default="large-v3-turbo")
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    from faster_whisper import WhisperModel
    MODEL_ROOT.mkdir(parents=True, exist_ok=True)
    model = WhisperModel(a.model, device="cpu", compute_type="int8", download_root=str(MODEL_ROOT), cpu_threads=4)
    report = {}
    for d in a.dirs:
        data = json.loads((d / "measurements.json").read_text(encoding="utf-8"))
        rows = []
        for s in data["samples"]:
            if s.get("take", 0) != 0 or not s.get("file"):
                continue
            segments, _ = model.transcribe(str(d / s["file"]), language="hi", beam_size=5, vad_filter=False,
                                           condition_on_previous_text=False)
            hyp = "".join(seg.text for seg in segments)
            ref = normalise(s["text"])
            rows.append(dict(scene=s.get("scene"), seconds=s.get("seconds"), stop=s.get("stop"), reference=ref,
                             transcript=hyp.strip(), cer=cer(ref, normalise(hyp))))
            print(d.name, s.get("scene"), f"CER {rows[-1]['cer']:.3f}", "|", hyp.strip(), flush=True)
        report[d.name] = dict(model=f"faster-whisper-{a.model}", cer_mean=statistics.mean(r["cer"] for r in rows),
                              cer_max=max(r["cer"] for r in rows), rows=rows)
        print(d.name, "mean CER", round(report[d.name]["cer_mean"], 3), "max", round(report[d.name]["cer_max"], 3), flush=True)
    if a.output:
        a.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
