"""Lower the game's own volume while a Hindi line plays, and undo that change in the captured audio.

Measured in evidence/duck-check-3: process-loopback capture is taken AFTER the Windows session volume
(20 % volume gave exactly -13.98 dB in the capture). So every gain change is logged with its
perf_counter time (same clock as capture QPC timestamps) and capture frames are multiplied by
1/gain, keeping the recognizer's input level unchanged while the player hears the game ducked.
All Windows audio calls run on one dedicated thread (COM objects are apartment-bound).
The game's original volume is always restored on close.
"""
import bisect
import queue
import threading
import time

import numpy as np


class Ducker:
    def __init__(self, pid, level=0.35, ramp_s=0.08, hold_s=0.35, trace=None):
        self.pid, self.level, self.ramp_s, self.hold_s = pid, level, ramp_s, hold_s
        self.trace = trace or (lambda *a, **k: None)
        self.times, self.gains = [0.0], [1.0]  # gain relative to the original volume, step function of time
        self.lock = threading.Lock()
        self.commands = queue.Queue()
        self.active = 0
        self.ready = threading.Event()
        self.available = False
        self.original = None
        self.thread = threading.Thread(target=self._worker, name="ducker", daemon=True)
        self.thread.start()
        self.ready.wait(5)

    def _session(self):
        import psutil
        from pycaw.pycaw import AudioUtilities
        try:
            tree = {self.pid, *(c.pid for c in psutil.Process(self.pid).children(recursive=True))}
        except psutil.Error:
            return None
        for s in AudioUtilities.GetAllSessions():
            if s.Process and s.Process.pid in tree:
                return s.SimpleAudioVolume
        return None

    def _worker(self):
        import comtypes
        comtypes.CoInitialize()
        volume = None
        try:
            volume = self._session()
            if volume is None:
                self.trace("ducking_unavailable", pid=self.pid, reason="no audio session for the game process tree")
                self.ready.set()
                return
            self.original = volume.GetMasterVolume()
            self.available = True
            self.trace("ducking_ready", pid=self.pid, original_volume=self.original, level=self.level)
            self.ready.set()
            deadline = None
            while True:
                timeout = None if deadline is None else max(0.0, deadline - time.monotonic())
                try:
                    cmd = self.commands.get(timeout=timeout)
                except queue.Empty:
                    cmd = "release"
                if cmd == "close":
                    break
                if cmd == "duck":
                    deadline = None
                    self._ramp(volume, self.level)
                elif cmd == "unduck":
                    deadline = time.monotonic() + self.hold_s  # hold so back-to-back lines do not pump
                elif cmd == "release":
                    deadline = None
                    with self.lock:
                        idle = self.active == 0
                    if idle:
                        self._ramp(volume, 1.0)
        except (OSError, RuntimeError, comtypes.COMError) as error:
            self.trace("ducking_failed",pid=self.pid,reason=repr(error))
        finally:
            self.available = False
            self.ready.set()
            try:
                if volume is not None and self.original is not None:
                    volume.SetMasterVolume(self.original, None)
                    self.trace("ducking_restored", volume=self.original)
            except (OSError, RuntimeError, comtypes.COMError) as error:
                self.trace("ducking_restore_failed",pid=self.pid,reason=repr(error))
            finally:
                with self.lock:
                    self.times.append(time.perf_counter())
                    self.gains.append(1.0)
                comtypes.CoUninitialize()

    def _ramp(self, volume, target, steps=4):
        start = self.gains[-1]
        if abs(start - target) < 1e-3:
            return
        for i in range(1, steps + 1):
            gain = start + (target - start) * i / steps
            volume.SetMasterVolume(max(0.0, min(1.0, self.original * gain)), None)
            with self.lock:
                self.times.append(time.perf_counter())
                self.gains.append(gain)
            time.sleep(self.ramp_s / steps)
        self.trace("ducked" if target < 1 else "unducked", gain=target)

    def duck(self):
        if self.available:
            with self.lock:
                self.active += 1
            self.commands.put("duck")

    def unduck(self):
        if self.available:
            with self.lock:
                self.active = max(0, self.active - 1)
                idle = self.active == 0
            if idle:
                self.commands.put("unduck")

    def gain_at(self, t):
        with self.lock:
            i = bisect.bisect_right(self.times, t) - 1
            return self.gains[max(0, i)]

    def compensate(self, raw, at):
        """int16 capture frame starting at `at` -> the frame as it would be at the game's full volume."""
        gain = self.gain_at(at)
        if gain >= 0.999:
            return raw
        return np.clip(raw.astype(np.float32) / gain, -32768, 32767).astype("<i2")

    def close(self):
        if self.thread.is_alive():
            self.commands.put("close")
            self.thread.join(5)


def process_output_states(pid, *, descendants=True):
    """Read mute and volume for matching sessions on the default Windows output."""
    import comtypes
    import psutil
    from pycaw.pycaw import AudioUtilities

    pids = {pid}
    if descendants:
        try:
            pids.update(child.pid for child in psutil.Process(pid).children(recursive=True))
        except psutil.NoSuchProcess:
            return []
    comtypes.CoInitialize()
    try:
        result = []
        for s in AudioUtilities.GetAllSessions():
            if s.ProcessId in pids:
                v = s.SimpleAudioVolume
                result.append({"pid":s.ProcessId,"muted":bool(v.GetMute()),"volume":float(v.GetMasterVolume())})
        return result
    finally:
        comtypes.CoUninitialize()


def own_output_state():
    """Return the mute and volume state of the renderer created by AnyDub."""
    import os
    states = process_output_states(os.getpid(), descendants=False)
    if states:
        state = max(states, key=lambda s: (not s["muted"], s["volume"]))
        return state["muted"], state["volume"]
