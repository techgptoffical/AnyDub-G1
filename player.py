"""Persistent low-latency dub output.

One WASAPI shared-mode stream stays open for the whole session, so a line costs no device open
(the per-line PortAudio open measured 0.6-1.0 s in evidence/clean-device). Lines are streamed:
playback can start on the first synthesized chunk while the rest is still being generated.
"""
import collections
import threading
import time

import numpy as np
import soxr


def wasapi_output():
    import sounddevice as sd
    apis = sd.query_hostapis()
    wasapi = next((i for i, h in enumerate(apis) if "WASAPI" in h["name"]), None)
    if wasapi is None:
        return None, None
    default = sd.query_devices(kind="output")["name"]
    device = apis[wasapi]["default_output_device"]
    for i, d in enumerate(sd.query_devices()):
        # Prefer the WASAPI endpoint that matches the system default output's name.
        if d["hostapi"] == wasapi and d["max_output_channels"] > 0 and d["name"].startswith(default[:24]):
            device = i
            break
    return device, int(sd.query_devices(device)["default_samplerate"])


class Utterance:
    """Chunk queue for one line. The producer appends float32 mono chunks at `rate` then calls close()."""

    def __init__(self, rate, out_rate, gain):
        self.convert = soxr.ResampleStream(rate, out_rate, 1, dtype="float32") if rate != out_rate else None
        self.gain = gain
        self.chunks = collections.deque()
        self.buffered = 0
        self.closed = False
        self.cursor = 0
        self.first_dac = None
        self.voiced_dac = None
        self.underruns = 0
        self.device_underflows = 0
        self.started = False
        self.done = threading.Event()
        self.error = None
        self.lock = threading.Lock()

    def push(self, y):
        y = np.asarray(y, dtype=np.float32).reshape(-1)
        if self.convert:
            y = self.convert.resample_chunk(y)
        with self.lock:
            if len(y):
                self.chunks.append(y * self.gain)
                self.buffered += len(y)

    def close(self):
        tail = self.convert.resample_chunk(np.zeros(0, np.float32), last=True) if self.convert else np.zeros(0, np.float32)
        with self.lock:
            if len(tail):
                self.chunks.append(tail * self.gain)
                self.buffered += len(tail)
            self.closed = True


class Player:
    """Plays utterances strictly in order, never overlapping two dub lines."""

    def __init__(self, prebuffer_s=0.12, sink="device"):
        self.sink = sink
        self.prebuffer_s = prebuffer_s
        self.queue = collections.deque()
        self.lock = threading.Lock()
        self.current = None
        self.stream = None
        self.rate = 48000
        if sink == "device":
            import sounddevice as sd
            device, rate = wasapi_output()
            self.rate = rate or 48000
            self.stream = sd.OutputStream(device=device, samplerate=self.rate, channels=2, dtype="float32",
                                          callback=self._callback, latency="low", blocksize=0)
            self.stream.start()
            self.output_latency = self.stream.latency
        else:
            self.output_latency = 0.0
            self._clock = threading.Thread(target=self._virtual_clock, daemon=True)
            self._stop = threading.Event()
            self._clock.start()

    def open(self, rate, gain=0.85):
        u = Utterance(rate, self.rate, gain)
        with self.lock:
            self.queue.append(u)
        return u

    def _fill(self, out, frames, dac_time):
        """Write `frames` mono samples into out (frames,) starting at estimated DAC time dac_time."""
        out.fill(0)
        pos = 0
        while pos < frames:
            with self.lock:
                if self.current is None and self.queue:
                    self.current = self.queue.popleft()
                u = self.current
            if u is None:
                return
            with u.lock:
                ready = u.closed or u.buffered >= self.prebuffer_s * self.rate
                if not u.started and not ready:
                    return
                if u.started and not u.chunks and not u.closed:
                    u.underruns += 1  # generation fell behind playback: a gap the listener can hear
                    return
                u.started = True
                if u.first_dac is None:
                    u.first_dac = dac_time + pos / self.rate
                while pos < frames and u.chunks:
                    c = u.chunks[0]
                    n = min(frames - pos, len(c))
                    seg = c[:n]
                    if u.voiced_dac is None:
                        hit = np.flatnonzero(np.abs(seg) > 0.015 * u.gain)
                        if hit.size:
                            u.voiced_dac = dac_time + (pos + int(hit[0])) / self.rate
                    out[pos:pos + n] = seg
                    pos += n
                    u.buffered -= n
                    u.cursor += n
                    if n == len(c):
                        u.chunks.popleft()
                    else:
                        u.chunks[0] = c[n:]
                finished = u.closed and not u.chunks
            if finished:
                u.end_dac = dac_time + pos / self.rate
                u.done.set()
                with self.lock:
                    self.current = None

    def _callback(self, outdata, frames, timing, status):
        dac = time.perf_counter() + (timing.outputBufferDacTime - timing.currentTime)
        if status.output_underflow and self.current is not None and self.current.started:
            self.current.device_underflows += 1
        mono = outdata[:, 0]
        self._fill(mono, frames, dac)
        outdata[:, 1] = mono

    def _virtual_clock(self):
        block = self.rate // 100
        buf = np.empty(block, np.float32)
        nxt = time.perf_counter()
        while not self._stop.is_set():
            self._fill(buf, block, nxt)
            nxt += block / self.rate
            time.sleep(max(0, nxt - time.perf_counter()))

    def busy(self):
        """True while a dub line is playing or queued (the next line would have to wait)."""
        with self.lock:
            return self.current is not None or bool(self.queue)

    def wait(self, u, timeout):
        if not u.done.wait(timeout):
            raise TimeoutError("Dub line did not finish playing")
        if u.error is not None:
            raise RuntimeError(f"Synthesis stopped after playback was queued: {u.error}") from u.error
        if u.voiced_dac is None:
            raise ValueError("No voiced output above measurement threshold")
        return u.voiced_dac, u.end_dac, u.underruns

    def close(self):
        if self.stream:
            self.stream.stop()
            self.stream.close()
        else:
            self._stop.set()
