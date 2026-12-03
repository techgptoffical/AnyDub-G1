"""Two-pass recognition study: does re-decoding each finished line with Parakeet TDT 0.6B v3 on the GPU beat the
streaming zipformer under a film mix, at an acceptable per-line cost?

Step 1 (engine .venv): cut reference-timed segments to 16 kHz mono WAVs.
  asr_refine_eval.py cut REFERENCE.json AUDIO.wav OUTDIR [--pad 0.3]
Step 2 (D:\\AnyDub-G1-venvs\\asr-gpu, onnxruntime-gpu + onnx-asr): decode every segment with both models.
  asr_refine_eval.py score OUTDIR
Writes OUTDIR/score.json with per-line text, WER per model and per-line decode milliseconds.
Segment timing comes from the reference here; the live engine would use its own endpointed spans.
"""
import argparse
import json
import os
from pathlib import Path
import re
import sys
import time


def words(text):
    return re.findall(r"[a-z0-9']+", text.lower())


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def cut(reference, audio, out, pad):
    import numpy as np
    import soundfile as sf
    import soxr
    out.mkdir(parents=True, exist_ok=True)
    ref = json.loads(Path(reference).read_text(encoding="utf-8"))
    y, sr = sf.read(audio, dtype="float32", always_2d=True)
    y = soxr.resample(y.mean(axis=1), sr, 16000)
    rows = []
    for i, line in enumerate(ref["lines"]):
        a, b = max(0, int((line["start"] - pad) * 16000)), min(len(y), int((line["end"] + pad) * 16000))
        path = out / f"seg-{i:03}.wav"
        sf.write(path, y[a:b], 16000, subtype="PCM_16")
        rows.append(dict(file=path.name, text=line["text"], seconds=(b - a) / 16000))
    (out / "segments.json").write_text(json.dumps(dict(reference=str(reference), audio=str(audio), pad=pad, rows=rows),
                                                  indent=2), encoding="utf-8")
    print(len(rows), "segments")


def score(out):
    import glob
    for d in glob.glob(str(Path(sys.executable).parent.parent / "Lib/site-packages/nvidia/*/bin")):
        os.add_dll_directory(d)
        os.environ["PATH"] = d + os.pathsep + os.environ["PATH"]
    import numpy as np
    import soundfile as sf
    import onnx_asr
    import sherpa_onnx
    seg = json.loads((out / "segments.json").read_text(encoding="utf-8"))
    t = time.perf_counter()
    parakeet = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v3", quantization="int8",
                                   providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    load_parakeet = time.perf_counter() - t
    z = r"G:\AnyDub G1\GameDubAI2\assets\asr"
    zip_rec = sherpa_onnx.OnlineRecognizer.from_transducer(
        tokens=z + r"\tokens.txt", encoder=z + r"\encoder-epoch-99-avg-1-chunk-16-left-64.int8.onnx",
        decoder=z + r"\decoder-epoch-99-avg-1-chunk-16-left-64.int8.onnx",
        joiner=z + r"\joiner-epoch-99-avg-1-chunk-16-left-64.int8.onnx", num_threads=1, sample_rate=16000,
        feature_dim=80, decoding_method="greedy_search")
    rows = []
    for r in seg["rows"]:
        y, _ = sf.read(out / r["file"], dtype="float32")
        s = zip_rec.create_stream()
        t = time.perf_counter()
        s.accept_waveform(16000, y)
        s.accept_waveform(16000, np.zeros(6400, np.float32))
        s.input_finished()
        while zip_rec.is_ready(s):
            zip_rec.decode_stream(s)
        z_ms = 1000 * (time.perf_counter() - t)
        z_text = zip_rec.get_result(s).strip()
        parakeet.recognize(y[:1600])  # keep the session warm for a fair per-line time
        t = time.perf_counter()
        p_text = parakeet.recognize(y)
        p_ms = 1000 * (time.perf_counter() - t)
        rows.append(dict(reference=r["text"], zipformer=z_text, parakeet=p_text, zipformer_ms=z_ms, parakeet_ms=p_ms,
                         seconds=r["seconds"]))
        print(f"{p_ms:6.0f} ms | REF {r['text']}\n         | ZIP {z_text}\n         | PKT {p_text}", flush=True)
    ref_w = [w for r in rows for w in words(r["reference"])]
    result = dict(segments=str(out), load_parakeet_s=load_parakeet,
                  providers=getattr(getattr(parakeet, "asr", parakeet), "_providers", None))
    for model in ("zipformer", "parakeet"):
        hyp = [w for r in rows for w in words(r[model])]
        result[f"{model}_wer"] = edit_distance(ref_w, hyp) / len(ref_w)
        ms = sorted(r[f"{model}_ms"] for r in rows)
        result[f"{model}_ms_p50"] = ms[len(ms) // 2]
        result[f"{model}_ms_max"] = ms[-1]
    result["rows"] = rows
    (out / "score.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cut")
    c.add_argument("reference")
    c.add_argument("audio")
    c.add_argument("out", type=Path)
    c.add_argument("--pad", type=float, default=0.3)
    s = sub.add_parser("score")
    s.add_argument("out", type=Path)
    a = p.parse_args()
    cut(a.reference, a.audio, a.out, a.pad) if a.cmd == "cut" else score(a.out)
