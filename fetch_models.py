"""Fetch explicitly selected research weights. All inference runs offline after setup."""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
DATA_ROOT = Path(os.environ.get("ANYDUB_DATA_HOME") or ROOT).resolve()
CINEMATIC_CONFIG = ROOT / "cinematic-runtime.json"


def cinematic_root():
    """Find the configured offline GPU runtime, including on a portable installation."""
    try:
        configured = json.loads(CINEMATIC_CONFIG.read_text(encoding="utf-8"))["root"]
        path = Path(configured)
        if path.is_absolute():
            return path
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return ROOT


CINEMATIC_ROOT = cinematic_root()
KOKORO = "https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/1939ad2a8e416c0acfeecc08a694d14ef25f2231/"
PIPER = "https://huggingface.co/rhasspy/piper-voices/resolve/5ec43b186ef915a195d3ddbcfd9916e76c503c3f/"
ASR = "https://huggingface.co/csukuangfj/sherpa-onnx-streaming-zipformer-en-2023-06-26/resolve/672fbf1b30579d6585301139bb363f42a0ad4a24/"
SPK = "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx"
ARGOS = "https://argos-net.com/v1/translate-en_hi-1_1.argosmodel"
VOICES = ("hf_alpha", "hf_beta", "hm_omega", "hm_psi")


def files(groups):
    if "vad" in groups:
        yield ("vad/silero.onnx",
               "https://raw.githubusercontent.com/snakers4/silero-vad/446da2ad95fc90d67a3b12e12ea3f5410b9b3ec4/src/silero_vad/data/silero_vad.onnx")
    if "kokoro" in groups:
        for name in ("onnx/model_quantized.onnx", "tokenizer.json", *[f"voices/{v}.bin" for v in VOICES]):
            yield "kokoro/" + name, KOKORO + name
    if "piper" in groups:
        for voice in ("pratham", "priyamvada"):
            for name in (f"hi_IN-{voice}-medium.onnx", f"hi_IN-{voice}-medium.onnx.json", "MODEL_CARD"):
                yield f"piper/{voice}/{name}", PIPER + f"hi/hi_IN/{voice}/medium/{name}"
    if "engine" in groups:
        for name in ("tokens.txt", *[f"{part}-epoch-99-avg-1-chunk-16-left-64.int8.onnx" for part in ("encoder","decoder","joiner")]):
            yield "asr/" + name, ASR + name
        yield "speaker/campplus.onnx", SPK
        yield "mt/translate.argosmodel", ARGOS


def download(item):
    name, url = item
    path = ASSETS / name
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = ROOT / "model-hashes.json"
    expected = json.loads(lock.read_text()).get(name) if lock.exists() else None
    if name == "speaker/campplus.onnx":
        expected = "98daf9bcf1c8abf3db374fec4c27a5eda7c58705bb3f180d057b085a72a88bb5"
    if not path.exists():
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            temp = Path(tmp.name)
        try:
            subprocess.run(["curl.exe", "-fLsS", "--retry", "3", "--connect-timeout", "15", "--max-time", "600", "-o", str(temp), url], check=True)
            if expected and digest(temp) != expected:
                raise ValueError(f"Unexpected sha256 for {name}")
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)
    checksum = digest(path)
    if expected and expected != checksum:
        raise ValueError(f"Checksum mismatch for {name}")
    if name.endswith(".argosmodel"):
        with zipfile.ZipFile(path) as archive:
            for entry in archive.namelist():
                dest = (path.parent / entry).resolve()
                if not dest.is_relative_to(path.parent.resolve()):
                    raise ValueError("Invalid archive path")
            archive.extractall(path.parent)
    print(f"{name} {path.stat().st_size:,} bytes", flush=True)
    return name, checksum


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("groups", nargs="+", choices=("kokoro", "piper", "engine", "vad"))
    groups = parser.parse_args().groups
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        checksums = dict(pool.map(download, files(groups)))
    (ASSETS / "last-download.json").write_text(json.dumps(checksums, indent=2))
