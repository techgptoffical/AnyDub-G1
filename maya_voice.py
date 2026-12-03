"""Maya 2 Native as a LiveDub voice: a localhost maya3 server in .venv-gpu, streamed over persistent HTTP.

The engine process stays torch-free. Audio arrives as raw s16le 24 kHz PCM in a chunked response, so the
first chunk can be played while the rest of the line is still being generated.
"""
from contextlib import closing, contextmanager
import base64
import http.client
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import threading
import time

import numpy as np

from fetch_models import CINEMATIC_ROOT, ROOT

# Hindi-trained conversational voices first, then other Hindi-capable built-ins. Distinct timbres per gender.
MALE = ("Ritvik", "Akshat", "Abhay", "Shaunak", "Vasant", "Sreekar", "Siddhant", "Anirban", "Nakul", "Satvik")
FEMALE = ("Ishwari", "Nivedita", "Vrinda", "Tanushree", "Charvi", "Malini", "Jahnavi", "Vaidehi", "Ahana")
MAYA_PYTHON = CINEMATIC_ROOT / ".venv-gpu/Scripts/python.exe"
DEFAULT_QUEUE_DEADLINE_MS = 8000


def queue_deadline_ms():
    # The previous 2 s default rejects the 3.28 s first chunk measured under GTA V load.
    value = float(os.getenv("LIVEDUB_MAYA_QUEUE_DEADLINE_MS", DEFAULT_QUEUE_DEADLINE_MS))
    if not math.isfinite(value) or not 0 < value < 60000:
        raise ValueError("Maya first-audio deadline must be above 0 and below 60000 ms")
    return value


@contextmanager
def maya_server(log, capacity=1024, timeout=600, depth_dtype=None, inline_rows=None, stop=None, precision="int8"):
    """precision: "int8" (backbone projections as int8 rows, Triton GEMV; needed to fit beside a game on 16 GB:
    evidence/vram-pressure-int8-lazy-20261202) or "bf16" (original weights). Listening approval for int8 is pending
    (evidence/panel-int8-20261202)."""
    if precision not in ("int8", "bf16"):
        raise ValueError("precision must be int8 or bf16")
    if stop is not None and stop.is_set():
        raise InterruptedError("Maya startup cancelled")
    python = MAYA_PYTHON
    if not python.is_file():
        raise RuntimeError("Create .venv-gpu (torch cu128 + maya3) to use the Maya voice")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = os.environ.copy()
    cache_dir = os.getenv("LIVEDUB_MAYA_HF_HOME",str(CINEMATIC_ROOT/"assets/hf"))
    env.update(MAYA3_LOW_RAM="1", HF_HOME=cache_dir, HF_HUB_OFFLINE="1", PYTHONIOENCODING="utf-8",
               MAYA3_INT8="1" if precision == "int8" else "0",
               PYTHONPATH=os.pathsep.join(filter(None, (str(ROOT), env.get("PYTHONPATH")))))  # int8_linear.py
    if inline_rows is None:
        args = [str(python), "-m", "maya3.server", "--ckpt", "maya-research/maya2-native", "--host", "127.0.0.1",
                "--max-seats", "1"]
    else:
        args = [str(python), str(ROOT/"maya_host.py"), "--inline-rows", str(inline_rows)]
    args.extend(("--port",str(port),"--capacity",str(capacity)))
    if depth_dtype:
        args.extend(("--depth-dtype",depth_dtype))
    args.extend(("--queue-deadline-ms",str(queue_deadline_ms())))
    with open(log, "wb") as f:
        proc = subprocess.Popen(args, env=env, stdout=f, stderr=subprocess.STDOUT,
                                creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            detail = None
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline and proc.poll() is None:
                if stop is not None and stop.is_set():
                    raise InterruptedError("Maya startup cancelled")
                try:
                    with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=2)) as conn:
                        conn.request("GET", "/health")
                        r = conn.getresponse()
                        body = json.loads(r.read() or b"{}")
                    if r.status == 200 and body.get("ready", body.get("status") in ("ok", "ready")):
                        break
                    detail = body.get("error") or detail
                except (OSError, http.client.HTTPException, ValueError):
                    pass
                if stop is None:
                    time.sleep(0.5)
                elif stop.wait(0.5):
                    raise InterruptedError("Maya startup cancelled")
            else:
                exited = proc.poll()
                reason = f"exit 0x{exited & 0xffffffff:08x}" if exited is not None else "startup timed out"
                raise RuntimeError(f"Maya voice server failed to start ({reason}; {detail or 'no health error'}). See {log}")
            yield port
        finally:
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


class MayaVoice:
    rate = 24000
    version = "maya2-native-87a83ef-c6b3768"
    gain = 1.0
    palette = {"lower": MALE, "higher": FEMALE}

    def __init__(self, port, capacity=1024, depth_dtype=None, inline_rows=None, precision="bf16"):
        self.port = port
        if capacity != 1024 or depth_dtype or inline_rows:
            self.version += f"-kv{capacity}-{depth_dtype or 'default'}-rows{inline_rows or 'default'}"
        if precision != "bf16":
            self.version += f"-{precision}"  # different audio, so cached lines must not be shared across precisions
        self.conn = None
        self.stop_reason = None
        # One request at a time (the server runs max_pending=1): real lines and keep-warm pings share this lock.
        self.lock = threading.RLock()
        self.last_use = time.monotonic()
        self.warm_stop = threading.Event()
        self.warm_thread = None
        self.warm_stats = dict(pings=0, failures=0, max_ms=0.0)

    def _connection(self):
        if self.conn is None:
            self.conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        return self.conn

    def close(self):
        self.warm_stop.set()
        if self.warm_thread is not None and self.warm_thread is not threading.current_thread():
            self.warm_thread.join(5)
        if self.conn is not None:
            self.conn.close()
            self.conn = None

    def keep_warm(self, interval=0.5):
        """Keep Maya's GPU memory resident while it waits for dialogue.

        When game + Maya + translator exceed dedicated VRAM, Windows evicts Maya's idle allocations and the next
        line stalls while they page back in (evidence/vram-pressure-20261202: 1.85 s vs 32 ms). A one-frame
        generation after each idle interval touches the backbone, depth decoder and codec again. It costs a little
        GPU time and may push the game's memory instead, so its effect on game frame times must be measured."""
        if self.warm_thread is not None:
            return

        def loop():
            conn = None
            body = json.dumps({"input": "ठीक", "language": "hi", "voice": self.palette["lower"][0],
                               "response_format": "pcm", "max_frames": 1, "normalize": False}).encode()
            while not self.warm_stop.wait(interval / 2):
                if time.monotonic() - self.last_use < interval or not self.lock.acquire(blocking=False):
                    continue
                try:
                    t = time.perf_counter()
                    conn = conn or http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
                    conn.request("POST", "/v1/audio/speech", body, {"Content-Type": "application/json"})
                    response = conn.getresponse()
                    response.read()
                    if response.status != 200 or response.will_close:
                        conn.close()
                        conn = None
                    if response.status != 200:
                        self.warm_stats["failures"] += 1
                    self.warm_stats["pings"] += 1
                    self.warm_stats["max_ms"] = max(self.warm_stats["max_ms"], 1000 * (time.perf_counter() - t))
                except (OSError, http.client.HTTPException):
                    self.warm_stats["failures"] += 1
                    if conn is not None:
                        conn.close()
                    conn = None
                finally:
                    self.last_use = time.monotonic()
                    self.lock.release()
            if conn is not None:
                conn.close()

        self.warm_thread = threading.Thread(target=loop, name="maya-keep-warm", daemon=True)
        self.warm_thread.start()

    @staticmethod
    def gender(voice):
        return "male" if voice in MALE else "female" if voice in FEMALE else None

    def chunks(self, text, voice):
        with self.lock:
            try:
                yield from self._chunks(text, voice)
            finally:
                self.last_use = time.monotonic()

    def _chunks(self, text, voice):
        self.stop_reason = None
        body = json.dumps({"input": text, "language": "hi", "voice": voice, "response_format": "pcm",
                           "stream_format": "sse", "normalize": True, "seed": 11}).encode()
        for attempt in (0, 1):
            conn = self._connection()
            try:
                conn.request("POST", "/v1/audio/speech", body, {"Content-Type": "application/json"})
                response = conn.getresponse()
                break
            except (ConnectionError, http.client.HTTPException, OSError):
                # A keep-alive socket closed by the server between lines: reconnect once.
                conn.close()
                self.conn = None
                if attempt:
                    raise
        if response.status != 200:
            detail = response.read()[:300].decode(errors="replace")
            if response.will_close:
                self.close()
            raise RuntimeError(f"Maya rejected the line ({response.status}): {detail}")
        try:
            for event in response:
                if not event.startswith(b"data:"):
                    continue
                packet = json.loads(event[5:])
                if packet["type"] == "speech.audio.delta":
                    pcm = base64.b64decode(packet["audio"],validate=True)
                    if len(pcm) % 2:
                        raise ValueError("Maya returned an incomplete PCM sample")
                    yield np.frombuffer(pcm,"<i2").astype(np.float32) / 32768
                elif packet["type"] == "speech.audio.done":
                    self.stop_reason = packet["usage"].get("reason")
        except (OSError, http.client.HTTPException, ValueError, KeyError) as ex:
            conn.close()
            self.conn = None
            raise RuntimeError("Maya aborted the line mid-stream") from ex
        if response.will_close:
            conn.close()
            self.conn = None
        if not self.stop_reason or not self.stop_reason.startswith("aeos"):
            raise RuntimeError(f"Maya did not reach the end of speech ({self.stop_reason or 'missing end event'})")
