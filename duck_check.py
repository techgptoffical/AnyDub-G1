"""Does lowering a process's Windows session volume also lower what process-loopback capture receives?

Plays a 440 Hz tone in a child process, captures that PID with LiveDub.Capture, and sets the child's
session volume to 20 % halfway through. Writes evidence/<out>/result.json with RMS before/after.
"""
import argparse
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import threading
import time
import wave
from array import array

import numpy as np

ROOT = Path(__file__).resolve().parent
RATE = 16000


def renderer(path):
    import winsound
    sys.stdin.buffer.read(1)
    winsound.PlaySound(str(path), winsound.SND_FILENAME)


def session_for(pid, timeout=5):
    import psutil
    from pycaw.pycaw import AudioUtilities
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        # The venv python.exe is a launcher; the audio session belongs to its child interpreter.
        tree = {pid, *(c.pid for c in psutil.Process(pid).children(recursive=True))}
        for s in AudioUtilities.GetAllSessions():
            if s.Process and s.Process.pid in tree:
                return s.SimpleAudioVolume
        time.sleep(0.1)
    raise RuntimeError("Renderer audio session not found")


def check(out):
    out.mkdir(parents=True, exist_ok=False)
    tone = out / "tone.wav"
    y = array("h", (int(6000 * math.sin(2 * math.pi * 440 * i / RATE)) for i in range(6 * RATE)))
    with wave.open(str(tone), "wb") as f:
        f.setparams((1, 2, RATE, 0, "NONE", ""))
        f.writeframes(y.tobytes())
    src = subprocess.Popen([sys.executable, __file__, "--render", str(tone)], stdin=subprocess.PIPE,
                           creationflags=subprocess.CREATE_NO_WINDOW)
    helper = subprocess.Popen([str(ROOT / "capture/bin/Release/net10.0-windows/LiveDub.Capture.exe"), str(src.pid)],
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=subprocess.CREATE_NO_WINDOW)
    try:
        if helper.stderr.readline().decode().strip() != "ready":
            raise RuntimeError("capture helper not ready")
        packets = []

        def drain():
            while header := helper.stdout.read(16):
                n, flag, qpc = struct.unpack("<IIQ", header)
                packets.append((qpc / 1e7, helper.stdout.read(n * 2)))
        reader = threading.Thread(target=drain, daemon=True)
        reader.start()
        src.stdin.write(b"x")
        src.stdin.close()
        volume = session_for(src.pid)
        original = volume.GetMasterVolume()
        muted = volume.GetMute()
        try:
            # The user's mixer had the Python session muted; unmute only for this test, restore below.
            volume.SetMute(0, None)
            volume.SetMasterVolume(1.0, None)
            time.sleep(3.0)
            changed_at = time.perf_counter()
            volume.SetMasterVolume(0.2, None)
            src.wait(timeout=10)
            time.sleep(0.3)
        finally:
            # Windows persists per-application session volume; never leave the interpreter quieted.
            volume.SetMasterVolume(original, None)
            volume.SetMute(muted, None)
    finally:
        for p in (helper, src):
            if p.poll() is None:
                p.terminate()
                p.wait()
    def rms(a, b):
        chunks = [np.frombuffer(d, "<i2").astype(float) for t, d in packets if a <= t < b]
        x = np.concatenate(chunks) if chunks else np.zeros(1)
        return float(np.sqrt(np.mean(x ** 2)))
    loud = [t for t, d in packets if d and np.abs(np.frombuffer(d, "<i2")).max() > 500]
    peaks = [int(np.abs(np.frombuffer(d, "<i2")).max()) for t, d in packets if d]
    print("packets", len(packets), "max peak", max(peaks, default=0), "changed_at", changed_at,
          "first/last packet t", packets[0][0] if packets else None, packets[-1][0] if packets else None)
    if not loud:
        raise RuntimeError("No tone captured")
    start = min(loud)
    before = rms(start + 0.5, changed_at - 0.1)
    after = rms(changed_at + 0.3, changed_at + 2.0)
    result = dict(rms_before=before, rms_after=after, ratio_db=20 * math.log10(max(after, 1e-9) / max(before, 1e-9)),
                  session_volume_after=0.2, expected_db_if_post_volume=20 * math.log10(0.2),
                  capture_is_pre_volume=abs(20 * math.log10(max(after, 1e-9) / max(before, 1e-9))) < 2)
    (out / "result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--render", type=Path)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    renderer(a.render) if a.render else check(a.output)
