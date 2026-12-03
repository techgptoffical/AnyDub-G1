"""Read-only setup and resource diagnostics for the Windows desktop app."""
import os
from pathlib import Path
import shutil

from audio_io import CAPTURE_HELPER
from engine import DEFAULT_MT_RELATIVE
from fetch_models import ASSETS, CINEMATIC_ROOT, files
from maya_voice import MAYA_PYTHON
from veena import server_binary
from windows_metrics import available_memory


def missing_components(mode, *, live=False):
    required = {ASSETS / name: name for name, _ in files({"engine", "vad"}) if not name.endswith(".argosmodel")}
    if live:
        required[CAPTURE_HELPER] = "Windows game audio capture helper"
    if mode == "local":
        required.update({ASSETS / name: name for name, _ in files({"kokoro"})})
        required[ASSETS/"mt/en_hi/model/model.bin"] = "offline Hindi translation model"
        required[ASSETS/"mt/en_hi/sentencepiece.model"] = "offline Hindi tokenizer"
    missing = [label for path, label in required.items() if not path.is_file()]
    if mode == "local" and not shutil.which("espeak-ng"):
        missing.append("eSpeak NG (required for the CPU preview)")
    if mode == "gpu":
        try:
            binary = server_binary()
        except RuntimeError:
            binary = None
        missing.extend(missing_cinematic(CINEMATIC_ROOT,MAYA_PYTHON,binary))
    return missing


def missing_cinematic(root, python, binary):
    missing = []
    if not python.is_file():
        missing.append("Maya GPU Python environment")
    if not (root/DEFAULT_MT_RELATIVE).is_file():
        missing.append("Gemma 4 E4B Hindi translation model")
    cache = Path(os.getenv("LIVEDUB_MAYA_HF_HOME", str(root/"assets/hf"))) / "hub"
    for repo, label in (("models--maya-research--maya2-native", "Maya 2 voice weights"),
                        ("models--kyutai--mimi", "Maya audio codec weights")):
        if not any(p.is_file() for p in (cache/repo/"snapshots").glob("*/*.safetensors")):
            missing.append(label)
    if not binary or not binary.is_file():
        missing.append("CUDA llama.cpp server")
    return missing
