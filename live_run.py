"""Time-limited live dubbing session against a running game PID, with clean shutdown of all services.

Usage: live_run.py --pid PID --seconds N --output DIR [engine.py options...]
The stop timer starts when the engine reports ready, so model loading does not eat the capture window.
Samples game CPU / working set and global GPU memory every 2 s into DIR/live-samples.jsonl.
"""
import json
import math
import os
import sys
import threading
import time

import psutil

from engine import parser, run_session
from game_bench import ResourceSampler


def main():
    p = parser()
    p.add_argument("--seconds", type=float, required=True, help="capture duration after the engine is ready")
    args = p.parse_args()
    if args.pid is None or not math.isfinite(args.seconds) or args.seconds <= 0:
        p.error("--pid and a positive --seconds are required")
    stop = threading.Event()
    timer = sample_thread = None

    def on_ready(out):
        nonlocal timer,sample_thread
        timer=threading.Timer(args.seconds,stop.set)
        timer.daemon=True
        timer.start()

        def sampler():
            with (out / "live-samples.jsonl").open("w", encoding="utf-8") as f:
                try:
                    resources=ResourceSampler(args.pid,engine_pid=os.getpid())
                except (psutil.Error,OSError) as error:
                    f.write(json.dumps(dict(t=time.perf_counter(),error=repr(error)))+"\n")
                    return
                try:
                    while not stop.is_set():
                        try:
                            row=resources.sample()
                            row["gpu"]="\n".join(row.get("gpu_global",()))
                        except (psutil.Error,OSError) as ex:
                            row=dict(t=time.perf_counter(),error=repr(ex))
                        f.write(json.dumps(row)+"\n")
                        f.flush()
                        stop.wait(2)
                finally:
                    resources.close()
        sample_thread=threading.Thread(target=sampler,daemon=True)
        sample_thread.start()

    try:
        out = run_session(args,stop,on_ready)
    finally:
        stop.set()
        if timer:
            timer.cancel()
        if sample_thread:
            sample_thread.join(3)
    print(out, flush=True)


if __name__ == "__main__":
    sys.exit(main())
