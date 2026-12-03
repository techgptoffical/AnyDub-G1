"""Verify Ducker end to end: the game-side level drops while ducked, the compensated capture stays level,
and the original session volume is restored. Uses a tone-playing child process instead of a game."""
import argparse
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import threading
import time

import numpy as np

from ducker import Ducker
from duck_check import ROOT, session_for


def verify(out):
    out.mkdir(parents=True, exist_ok=False)
    tone = Path(__file__).with_name("evidence") / "duck-check-3" / "tone.wav"
    src = subprocess.Popen([sys.executable, str(ROOT / "duck_check.py"), "--render", str(tone)], stdin=subprocess.PIPE,
                           creationflags=subprocess.CREATE_NO_WINDOW)
    helper = subprocess.Popen([str(ROOT / "capture/bin/Release/net10.0-windows/LiveDub.Capture.exe"), str(src.pid)],
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=subprocess.CREATE_NO_WINDOW)
    events = []
    packets = []
    try:
        if helper.stderr.readline().decode().strip() != "ready":
            raise RuntimeError("capture helper not ready")

        def drain():
            while header := helper.stdout.read(16):
                n, flag, qpc = struct.unpack("<IIQ", header)
                packets.append((qpc / 1e7, np.frombuffer(helper.stdout.read(n * 2), "<i2")))
        threading.Thread(target=drain, daemon=True).start()
        src.stdin.write(b"x")
        src.stdin.close()
        session = session_for(src.pid)
        muted, before_volume = session.GetMute(), session.GetMasterVolume()
        session.SetMute(0, None)  # the user's mixer mutes the Python session; restored below
        try:
            ducker = Ducker(src.pid, level=0.35, trace=lambda stage, **k: events.append(dict(stage=stage, t=time.perf_counter(), **k)))
            time.sleep(1.5)
            t_duck = time.perf_counter()
            ducker.duck()
            time.sleep(2.0)
            t_unduck = time.perf_counter()
            ducker.unduck()
            src.wait(timeout=10)
            ducker.close()
            after_volume = session.GetMasterVolume()
        finally:
            session.SetMute(muted, None)
        time.sleep(0.3)
    finally:
        for p in (helper, src):
            if p.poll() is None:
                p.terminate()
                p.wait()

    def rms(chunks):
        x = np.concatenate([c.astype(float) for c in chunks]) if chunks else np.zeros(1)
        return float(np.sqrt(np.mean(x ** 2)))
    windows = {"before": (t_duck - 1.0, t_duck - 0.05), "ducked": (t_duck + 0.25, t_unduck - 0.05),
               "after": (t_unduck + 0.35 + 0.25, t_unduck + 1.2)}
    raw = {k: rms([c for t, c in packets if a <= t < b]) for k, (a, b) in windows.items()}
    comp = {k: rms([ducker.compensate(c, t) for t, c in packets if a <= t < b]) for k, (a, b) in windows.items()}
    db = lambda x, ref: 20 * math.log10(max(x, 1e-9) / max(ref, 1e-9))
    result = dict(raw_rms=raw, compensated_rms=comp, raw_ducked_db=db(raw["ducked"], raw["before"]),
                  compensated_ducked_db=db(comp["ducked"], comp["before"]),
                  compensated_after_db=db(comp["after"], comp["before"]),
                  session_volume_before=before_volume, session_volume_after=after_volume,
                  events=[e["stage"] for e in events])
    result["passed"] = (result["raw_ducked_db"] < -6 and abs(result["compensated_ducked_db"]) < 1.0
                        and abs(result["compensated_after_db"]) < 1.0 and abs(after_volume - before_volume) < 1e-3)
    (out / "result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    verify(p.parse_args().output)
