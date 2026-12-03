"""Process-only capture, paced WAV input and scheduled PCM output."""
import os
from pathlib import Path
import struct
import subprocess
import threading
import time
import numpy as np
import psutil
import soundfile as sf
import soxr

from fetch_models import ROOT

RATE = 16000
FRAME = 320
CAPTURE_HELPER = ROOT / "capture/bin/Release/net10.0-windows/LiveDub.Capture.exe"


def game_processes(remembered=()):
    """Find running library titles and previously selected executables."""
    found = []
    remembered = {os.path.normcase(path) for path in remembered}
    for p in psutil.process_iter(["pid","name","exe"]):
        name,path = p.info["name"],p.info["exe"]
        if not name or not path or p.pid == os.getpid():
            continue
        normalized = os.path.normcase(path)
        if normalized in remembered or (
            any(folder in normalized for folder in ("\\steamapps\\common\\","\\xboxgames\\","\\epic games\\"))
            and not any(word in name.lower() for word in ("crash","launcher","helper","service","overlay"))
        ):
            found.append((p.pid,name,path))
    return sorted(found, key=lambda item: (os.path.normcase(item[2]) not in remembered,item[1].casefold(),item[0]))


def live_frames(pid, stop, event, *, channels=1):
    if channels not in (1, 2):
        raise ValueError("Capture channels must be 1 or 2")
    if pid in {os.getpid(), *(p.pid for p in psutil.Process().parents())}:
        raise ValueError("Choose a game process outside the LiveDub process tree")
    if not CAPTURE_HELPER.is_file():
        raise FileNotFoundError("The Windows capture helper is missing. Run Setup AnyDub.cmd.")
    command = [str(CAPTURE_HELPER), str(pid)]
    if channels == 2:
        command.append("2")
    stride = channels * 2
    block_size = FRAME * stride
    proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            creationflags=subprocess.CREATE_NO_WINDOW)
    done = threading.Event()
    def cancel():
        while not done.wait(.05):
            if stop.is_set():
                proc.terminate()
                return
    threading.Thread(target=cancel,daemon=True).start()
    pending, beginning = b"", None
    try:
        ready = proc.stderr.readline().decode(errors="replace").strip()
        if ready != "ready":
            raise RuntimeError(ready or "Process audio activation failed")
        event("capture_ready", pid=pid, channels=channels)
        while not stop.is_set():
            packet = proc.stdout.read(16)
            if not packet:
                break
            if len(packet) != 16:
                if stop.is_set():
                    break
                raise IOError("Truncated capture packet header")
            n, flags, ticks = struct.unpack("<IIQ", packet)
            if n > RATE:
                raise IOError("Unsupported packet size")
            data = proc.stdout.read(n*stride)
            if len(data) != n*stride:
                if stop.is_set():
                    break
                raise IOError("Truncated capture packet")
            at = ticks / 1e7 if not flags & 4 else time.perf_counter()-n/RATE
            if flags & 4:
                event("capture_clock_estimated")
            if flags & 1:
                event("capture_discontinuity", discarded_partial_samples=len(pending)//stride)
                pending, beginning = b"", None
                yield None, at
            if not pending:
                beginning = at
            pending += data
            while len(pending) >= block_size:
                samples = np.frombuffer(pending[:block_size], "<i2")
                yield (samples.reshape(-1, channels) if channels > 1 else samples), beginning
                pending = pending[block_size:]
                beginning += FRAME/RATE
        if not stop.is_set() and proc.wait(timeout=3) != 0:
            raise RuntimeError(proc.stderr.read().decode(errors="replace").strip() or "Capture process failed")
    finally:
        done.set()
        if proc.poll() is None:
            proc.terminate()
        proc.wait()
        proc.stdout.close()
        proc.stderr.close()


def replay_frames(path, stop, event, repeat=1, *, paced=True, channel="mix"):
    if channel not in ("mix", "left", "right", "center"):
        raise ValueError("Replay channel must be mix, left, right, or center")
    elapsed = 0
    epoch = time.perf_counter()
    event("replay_clock", epoch=epoch, repeat=repeat, path=str(Path(path).resolve()), paced=paced, channel=channel)
    for _ in range(repeat):
        with sf.SoundFile(path) as reader:
            if channel != "mix" and reader.channels != 2:
                raise ValueError("Selected channel processing requires stereo audio")
            focus = None
            if channel == "center":
                if reader.samplerate != RATE:
                    raise ValueError("Center focus expects a 16 kHz stereo recording")
                from stereo_focus import StereoFocus
                focus = StereoFocus()
            convert = soxr.ResampleStream(reader.samplerate,RATE,1,dtype="float32") if reader.samplerate != RATE else None
            tail = np.empty(0, dtype=np.float32)
            while not stop.is_set():
                block = reader.read(4096, dtype="float32", always_2d=True)
                if focus:
                    mono = focus.feed(block,last=not len(block))
                elif channel == "mix":
                    mono = block.mean(axis=1)
                else:
                    mono = block[:,0 if channel == "left" else 1]
                if convert:
                    mono = convert.resample_chunk(mono, last=not len(block))
                samples = np.concatenate((tail, mono))
                for i in range(0, len(samples)//FRAME*FRAME, FRAME):
                    at = epoch + elapsed / RATE
                    elapsed += FRAME
                    if stop.is_set() or (paced and stop.wait(max(0, epoch + elapsed/RATE-time.perf_counter()))):
                        return
                    yield (np.clip(samples[i:i+FRAME], -1, 1)*32767).astype("<i2"), at
                tail = samples[len(samples)//FRAME*FRAME:]
                if not len(block):
                    if len(tail):
                        at = epoch + elapsed/RATE
                        elapsed += len(tail)
                        if stop.is_set() or (paced and stop.wait(max(0, epoch+elapsed/RATE-time.perf_counter()))):
                            return
                        yield (np.pad(tail,(0,FRAME-len(tail)))*32767).clip(-32768,32767).astype("<i2"), at
                    break
        if stop.is_set():
            return


def play(y, rate, gain, sink):
    """Return estimated first voiced DAC instant, completion time, and callback underruns."""
    voiced = np.flatnonzero(np.abs(y) > 0.015)
    if not voiced.size:
        raise ValueError("No voiced output above measurement threshold")
    offset = int(voiced[0])/rate
    if sink == "clock":
        start = time.perf_counter()
        time.sleep(len(y)/rate)
        return start+offset, time.perf_counter(), 0
    import sounddevice as sd
    finished = threading.Event()
    cursor, first_dac, underruns = 0, None, 0
    def callback(outdata, frames, timing, status):
        nonlocal cursor, first_dac, underruns
        if status.output_underflow:
            underruns += 1
        if first_dac is None:
            first_dac = time.perf_counter() + (timing.outputBufferDacTime-timing.currentTime)
        n = min(frames, len(y)-cursor)
        outdata.fill(0)
        outdata[:n,0] = y[cursor:cursor+n] * gain
        cursor += n
        if cursor == len(y):
            raise sd.CallbackStop
    with sd.OutputStream(samplerate=rate, channels=1, dtype="float32", callback=callback,
                         finished_callback=finished.set, latency="low"):
        if not finished.wait(len(y)/rate+5):
            raise TimeoutError("Playback device did not drain")
    if first_dac is None or cursor != len(y):
        raise RuntimeError("Incomplete audio device playback")
    return first_dac+offset, time.perf_counter(), underruns

