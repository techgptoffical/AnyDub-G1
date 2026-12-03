"""Repeatable stand-in for a running game while benchmarking dubbing components (run with .venv-gpu).

Calibrated to the capped GTA V Enhanced session (evidence/gta5-live-3, gta5-baseline-capped-samples.json):
~6 GB VRAM resident, GPU work paced at 60 frames/s, ~2.6 CPU threads busy. It is NOT a substitute for a
final live game test: real games also contend for PCIe, memory bandwidth and the audio engine.

  load_sim.py --vram-gb 6 --gpu-ms 8 --fps 60 --cpu-threads 2.6 --seconds 600
Writes one JSON line per second to stdout (achieved fps, GPU ms per frame).
"""
import argparse
import json
import math
import multiprocessing as mp
from pathlib import Path
import time


def cpu_burner(duty, stop):
    period = 0.02
    while not stop.is_set():
        start = time.perf_counter()
        while time.perf_counter() - start < period * duty:
            pass
        time.sleep(period * (1 - duty))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--vram-gb", type=float, default=6.0)
    p.add_argument("--gpu-ms", type=float, default=8.0, help="GPU work per frame")
    p.add_argument("--fps", type=float, default=60.0)
    p.add_argument("--cpu-threads", type=float, default=2.6)
    p.add_argument("--seconds", type=float, default=600)
    p.add_argument("--stop-file", type=Path, help="Stop cleanly when this file appears")
    a = p.parse_args()
    if (not all(math.isfinite(value) for value in (a.vram_gb,a.gpu_ms,a.fps,a.cpu_threads,a.seconds))
            or not 0 < a.vram_gb or not 0 < a.gpu_ms or not 0 < a.fps
            or not 0 <= a.cpu_threads <= mp.cpu_count() or not 0 < a.seconds):
        p.error("Load parameters must be finite and positive. CPU load may be zero.")
    stop = mp.Event()
    procs = []
    whole, frac = int(a.cpu_threads), a.cpu_threads - int(a.cpu_threads)
    import torch
    hold = torch.empty(int(a.vram_gb * 2**30), dtype=torch.uint8, device="cuda")
    hold.fill_(1)
    x = torch.randn(2048, 2048, device="cuda", dtype=torch.float16)
    # Calibrate matmuls per frame to the requested GPU milliseconds.
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(20):
        x @ x
    torch.cuda.synchronize()
    per = (time.perf_counter() - t) / 20
    reps = max(1, round(a.gpu_ms / 1000 / per))
    frame = 1 / a.fps
    end = time.monotonic() + a.seconds
    try:
        for duty in [1.0] * whole + ([frac] if frac > 0.05 else []):
            proc = mp.Process(target=cpu_burner, args=(duty, stop), daemon=True)
            proc.start()
            procs.append(proc)
        next_frame = last_report = time.perf_counter()
        frames, gpu_s = 0, 0.0
        while time.monotonic() < end and not (a.stop_file and a.stop_file.exists()):
            g0 = time.perf_counter()
            for _ in range(reps):
                x @ x
            torch.cuda.synchronize()
            gpu_s += time.perf_counter() - g0
            frames += 1
            next_frame += frame
            time.sleep(max(0, next_frame - time.perf_counter()))
            now = time.perf_counter()
            if now - last_report >= 1:
                print(json.dumps(dict(stage="load_sample", t=now, fps=frames / (now - last_report),
                                      gpu_ms=1000 * gpu_s / max(1, frames),
                                      vram_gb=torch.cuda.memory_reserved() / 2**30)), flush=True)
                frames, gpu_s, last_report = 0, 0.0, now
    finally:
        stop.set()
        for process in procs:
            process.join(2)
            if process.is_alive():
                process.terminate()
                process.join()
        del hold


if __name__ == "__main__":
    main()
