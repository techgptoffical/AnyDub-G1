"""Second-pass English recognition on the GPU (Parakeet TDT 0.6B v3, CC-BY-4.0) for finished dialogue lines.

The streaming zipformer stays in charge of live partials and line boundaries; this re-decodes each finished line's
audio. Sintel film mix: WER 29.8 % (zipformer) -> 9.5 % (fp32, 106 ms, 3.1 GB VRAM) / 13.1 % (fp16, 200 ms, 1.5 GB)
(evidence/asr-refine-20261202). The server runs in the GPU recognition environment (onnxruntime-gpu + onnx-asr), so the
engine process never loads onnxruntime-gpu next to its CPU onnxruntime.

Server (GPU env):  python asr_refiner.py serve --profile parakeet-fp32|parakeet-fp16
Protocol on stdin/stdout: request = 4-byte little-endian sample count + int16 PCM at 16 kHz;
reply = one JSON line {"text": ..., "ms": ...}. The first line written is {"ready": true, "load_ms": ...}.
"""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import threading
import time

ASR_GPU_PYTHON = Path(os.getenv("LIVEDUB_ASR_GPU_PYTHON", r"D:\AnyDub-G1-venvs\asr-gpu\Scripts\python.exe"))
MODELS = {"parakeet-fp32": Path(os.getenv("LIVEDUB_PARAKEET_FP32", r"D:\AnyDub-G1-models\parakeet-tdt-0.6b-v3-fp32")),
          "parakeet-fp16": Path(os.getenv("LIVEDUB_PARAKEET_FP16", r"D:\AnyDub-G1-models\parakeet-tdt-0.6b-v3-fp16"))}


def serve(profile):
    import glob
    for d in glob.glob(str(Path(sys.executable).parent.parent / "Lib/site-packages/nvidia/*/bin")):
        os.add_dll_directory(d)
        os.environ["PATH"] = d + os.pathsep + os.environ["PATH"]
    import numpy as np
    import onnxruntime as ort
    import onnx_asr
    ort.set_default_logger_severity(3)
    t = time.perf_counter()
    model = onnx_asr.load_model("nemo-conformer-tdt", path=str(MODELS[profile]), providers=["CUDAExecutionProvider"],
                                provider_options=[{"arena_extend_strategy": "kSameAsRequested"}])
    model.recognize(np.zeros(16000, np.float32))  # build CUDA kernels before the first real line
    out = sys.stdout.buffer
    out.write((json.dumps({"ready": True, "load_ms": 1000 * (time.perf_counter() - t)}) + "\n").encode())
    out.flush()
    stdin = sys.stdin.buffer
    while True:
        header = stdin.read(4)
        if len(header) < 4:
            return
        n = struct.unpack("<I", header)[0]
        pcm = stdin.read(n * 2)
        if len(pcm) != n * 2:
            return
        t = time.perf_counter()
        try:
            text = model.recognize(np.frombuffer(pcm, "<i2").astype(np.float32) / 32768) if n else ""
            reply = {"text": text.strip(), "ms": 1000 * (time.perf_counter() - t)}
        except Exception as ex:  # report, keep serving
            reply = {"error": repr(ex)[:300]}
        out.write((json.dumps(reply, ensure_ascii=False) + "\n").encode("utf-8"))
        out.flush()


class Refiner:
    """Engine-side client. Thread-safe; one request at a time."""

    def __init__(self, proc):
        self.proc = proc
        self.lock = threading.Lock()
        self.version = None

    def recognize(self, samples, timeout=5.0):
        import numpy as np
        pcm = (np.clip(samples, -1, 0.99997) * 32768).astype("<i2").tobytes()
        with self.lock:
            if self.proc.poll() is not None:
                raise RuntimeError(f"ASR refiner exited ({self.proc.returncode})")
            self.proc.stdin.write(struct.pack("<I", len(pcm) // 2) + pcm)
            self.proc.stdin.flush()
            result = {}
            reader = threading.Thread(target=lambda: result.update(line=self.proc.stdout.readline()), daemon=True)
            reader.start()
            reader.join(timeout)
            if "line" not in result:
                # A stuck GPU call: the reply stream would desynchronise, so this refiner is no longer usable.
                self.proc.kill()
                raise TimeoutError("ASR refiner did not answer in time")
            reply = json.loads(result["line"] or b"{}")
        if "error" in reply or "text" not in reply:
            raise RuntimeError(reply.get("error", "empty refiner reply"))
        return reply["text"], reply["ms"]


@contextmanager
def refiner_server(profile, log, timeout=180):
    if profile not in MODELS:
        raise ValueError(f"unknown ASR refine profile {profile}")
    if not ASR_GPU_PYTHON.is_file() or not MODELS[profile].is_dir():
        raise FileNotFoundError(f"ASR refiner runtime or model missing ({ASR_GPU_PYTHON}, {MODELS[profile]})")
    with open(log, "wb") as err:
        proc = subprocess.Popen([str(ASR_GPU_PYTHON), str(Path(__file__).resolve()), "serve", "--profile", profile],
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            ready = {}
            t = threading.Thread(target=lambda: ready.update(line=proc.stdout.readline()), daemon=True)
            t.start()
            t.join(timeout)
            info = json.loads(ready.get("line") or b"{}")
            if not info.get("ready"):
                raise RuntimeError(f"ASR refiner failed to start ({proc.poll()}). See {log}")
            client = Refiner(proc)
            client.version = f"{profile}:{info.get('load_ms', 0):.0f}"
            yield client
        finally:
            if proc.poll() is None:
                proc.stdin.close()
                try:
                    proc.wait(10)
                except subprocess.TimeoutExpired:
                    proc.kill()


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "serve" and sys.argv[2] == "--profile":
        serve(sys.argv[3])
    else:
        raise SystemExit("usage: asr_refiner.py serve --profile parakeet-fp32|parakeet-fp16")
