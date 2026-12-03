"""Record a running game's own audio (16 kHz process loopback, optionally stereo) for the
reusable real-game benchmark dataset. Replay later with engine.py --wav / replay_gpu.ps1.

Usage:
  record_game.py --name GTA5_Enhanced.exe --seconds 900 --label cutscenes-1 [--split dev|validation]
Writes <root>/<split>/<label>.wav and <label>.json (game, pid, start time, duration, discontinuities).
Default root D:\\AnyDub-G1-data\\game-audio. Refuses to start with < 2 GB free.
"""
import argparse
from collections import Counter
import json
import math
import shutil
import sys
import threading
import time
import wave
from pathlib import Path

import numpy as np
import psutil

from audio_io import RATE, live_frames

DEFAULT_ROOT = Path(r"D:\AnyDub-G1-data\game-audio")


def find_pid(name):
    matches = [p for p in psutil.process_iter(["pid", "name", "memory_info"]) if (p.info["name"] or "").lower() == name.lower()]
    if not matches:
        raise SystemExit(f"{name} is not running")
    # A stale instance can linger with a tiny working set; record the active one.
    return max(matches, key=lambda p: p.info["memory_info"].rss).pid


def write_silence(writer, count, channels):
    stride = channels * 2
    block = bytes(RATE * stride)
    while count:
        frames = min(count, RATE)
        writer.writeframesraw(block[:frames * stride])
        count -= frames


def record(pid, seconds, out_wav, meta, *, channels=1):
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Recording duration must be finite and positive")
    if channels not in (1, 2):
        raise ValueError("Recording channels must be 1 or 2")
    stop = threading.Event()
    events = Counter()
    gaps = []
    timer = threading.Timer(seconds, stop.set)
    frames_written = captured = inserted = peak = 0
    sum_squares = 0.0
    max_frames = math.ceil(seconds * RATE)
    first_at = None
    discontinuity = False
    status = "complete"
    t0 = time.time()
    started = time.perf_counter()

    def event(stage, **fields):
        events[stage] += 1

    sidecar = out_wav.with_suffix(".json")
    if sidecar.exists():
        raise FileExistsError(sidecar)
    with out_wav.open("xb") as stream, wave.open(stream, "wb") as w:
        w.setparams((channels, 2, RATE, 0, "NONE", ""))
        timer.start()
        try:
            for raw, at in live_frames(pid, stop, event, channels=channels):
                if raw is None:
                    discontinuity = True
                    continue
                if first_at is None:
                    first_at = at
                if discontinuity:
                    delta = round((at - first_at) * RATE) - frames_written
                    padding = min(max(delta, 0), max_frames - frames_written)
                    gaps.append({"sample_offset": frames_written, "clock_delta_samples": delta,
                                 "inserted_silence_samples": padding})
                    write_silence(w, padding, channels)
                    frames_written += padding
                    inserted += padding
                    discontinuity = False
                block = raw[:max_frames - frames_written]
                w.writeframesraw(block.tobytes())
                frames_written += len(block)
                captured += len(block)
                if len(block):
                    samples = block.reshape(-1).astype(np.float64)
                    sum_squares += float(samples @ samples)
                    peak = max(peak, int(np.abs(samples).max()))
                if frames_written >= max_frames:
                    break
                if frames_written % (RATE * 60) < len(block):
                    print(f"{frames_written / RATE / 60:.0f} min recorded", flush=True)
        except KeyboardInterrupt:
            status = "interrupted"
        except Exception:
            status = "capture_failed"
            raise
        finally:
            timer.cancel()
            stop.set()
            if not frames_written and status == "complete":
                status = "no_audio"
            meta.update(started_unix=t0, duration_s=frames_written / RATE, capture_elapsed_s=time.perf_counter()-started,
                        rate=RATE, channels=channels, status=status, captured_samples=captured, inserted_silence_samples=inserted,
                        captured_peak_pcm=peak, captured_rms_pcm=math.sqrt(sum_squares / (captured*channels)) if captured else 0.0,
                        discontinuities=events["capture_discontinuity"], clock_estimated=events["capture_clock_estimated"],
                        capture_gaps=gaps, trailing_discontinuity=discontinuity)
            with sidecar.open("x", encoding="utf-8") as output:
                json.dump(meta, output, indent=2)
    print(json.dumps(meta), flush=True)
    return meta


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="GTA5_Enhanced.exe")
    p.add_argument("--pid", type=int)
    p.add_argument("--seconds", type=float, required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--split", choices=("dev", "validation"), default="dev")
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--notes", default="")
    p.add_argument("--stereo", action="store_true", help="Preserve left and right for dialogue isolation experiments")
    a = p.parse_args()
    if not math.isfinite(a.seconds) or a.seconds <= 0:
        p.error("--seconds must be finite and positive")
    if a.pid is not None and a.pid <= 0:
        p.error("--pid must be positive")
    if Path(a.label).name != a.label or a.label in ("", ".", "..") or ":" in a.label:
        p.error("--label must be a single Windows filename component")
    out_dir = a.root / a.split
    out_dir.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(out_dir).free
    if free < 2 * 2**30:
        raise SystemExit(f"Only {free / 2**30:.1f} GB free on {out_dir}; need 2 GB")
    out = out_dir / f"{a.label}.wav"
    if out.exists() or out.with_suffix(".json").exists():
        raise SystemExit(f"{out} exists; choose a new label")
    pid = a.pid if a.pid is not None else find_pid(a.name)
    try:
        process = psutil.Process(pid)
        game = process.name()
        process_started_unix = process.create_time()
    except psutil.Error as error:
        raise SystemExit(f"Could not identify capture target PID {pid}: {error}") from error
    meta = dict(game=game, pid=pid, process_started_unix=process_started_unix,
                label=a.label, split=a.split, notes=a.notes,
                note="Game audio only (process loopback). Not for redistribution: game audio is copyrighted.")
    try:
        from ducker import process_output_states
        meta["input_mixer_sessions"] = process_output_states(pid)
    except Exception as error:
        meta["input_mixer_unavailable"] = repr(error)
    sessions = meta.get("input_mixer_sessions", [])
    if sessions and all(s["muted"] or s["volume"] < .01 for s in sessions):
        print("The selected process is muted or nearly silent in the Windows volume mixer.",file=sys.stderr)
    print(f"Recording {game} (PID {pid}) for {a.seconds:.0f} s to {out}", flush=True)
    result = record(pid, a.seconds, out, meta, channels=2 if a.stereo else 1)
    if result["status"] == "no_audio":
        raise SystemExit("No audio was captured. See the recording metadata.")
    if result["status"] == "complete" and result["captured_rms_pcm"] < 1.0:
        print("The recording is near digital silence. Check the target and its audio output before using it as benchmark evidence.",
              file=sys.stderr)


if __name__ == "__main__":
    main()
