"""Measure Maya first-audio time and real-time factor by line length, whole vs clause-split, with and
without the game-load simulator. One Maya server; the simulator runs in .venv-gpu as a separate process.

  voice_load_bench.py OUT [--load] [--repeats 3]
"""
import argparse
from contextlib import contextmanager
import json
import os
import math
from pathlib import Path
import statistics
import subprocess
import time

import psutil

from fetch_models import ROOT
from maya_voice import MAYA_PYTHON, MayaVoice, maya_server
from readiness import available_memory
from windows_metrics import growable_commit_headroom

ALLOW_PAGEFILE_GROWTH = False
from text_norm import tts_clauses

LINES = {
    "short": "चलो, जल्दी करो!",
    "medium": "मीरा, सात बजे पुल के पास मिलना। दूसरा रास्ता बंद है।",
    "long": "अगर आज रात हमने उसे नहीं रोका, तो पूरा शहर जल जाएगा और कोई भी हमें माफ़ नहीं करेगा। "
            "अभी निकलो, वरना देर हो जाएगी।",
}


def measure(voice, text, voice_name, split):
    parts = tts_clauses(text) if split else [text]
    start = time.perf_counter()
    first, samples = None, 0
    for part in parts:
        before = samples
        for chunk in voice.chunks(part, voice_name):
            if len(chunk) and first is None:
                first = time.perf_counter() - start
            samples += len(chunk)
        if samples == before:
            raise RuntimeError("Maya returned an empty section of dialogue")
    total = time.perf_counter() - start
    return dict(first_ms=1000 * first, total_ms=1000 * total, audio_s=samples / voice.rate,
                rtf=total / (samples / voice.rate), clauses=len(parts),
                clause_lengths=[len(part) for part in parts])


def check_headroom(commit_needed, vram_needed):
    ram, commit = available_memory()
    output = subprocess.check_output(
        ["nvidia-smi","--query-gpu=memory.free","--format=csv,noheader,nounits"],
        text=True, timeout=5, creationflags=subprocess.CREATE_NO_WINDOW,
    )
    vram = int(output.splitlines()[0])/1024
    snapshot = dict(ram_free_gib=ram, commit_free_gib=commit, cuda_free_gib=vram)
    usable = commit
    if ALLOW_PAGEFILE_GROWTH:
        # Opt-in: count pagefile growth up to its configured maximum (Windows grows it on demand).
        usable, _ = growable_commit_headroom()
        snapshot["commit_growable_gib"] = usable
    if usable < commit_needed or vram < vram_needed:
        raise RuntimeError(f"Insufficient benchmark headroom. Windows commit {usable:.2f}/{commit_needed:.2f} GiB, "
                           f"CUDA VRAM {vram:.2f}/{vram_needed:.2f} GiB available.")
    return snapshot


def load_sample(process, log, vram_gb):
    if process.poll() is not None:
        raise RuntimeError(f"Gaming load simulator exited with status {process.returncode}. See {log}.")
    for line in reversed(log.read_bytes().splitlines()):
        try:
            row = json.loads(line)
        except (ValueError, UnicodeError):
            continue
        if (row.get("stage") == "load_sample" and row.get("vram_gb",0) >= vram_gb
                and row.get("fps",0) > 0 and time.perf_counter()-row["t"] < 8):
            return row


@contextmanager
def simulated_load(output, vram_gb):
    log = output/"load_sim.jsonl"
    stop = (output/"stop-load").resolve()
    with log.open("xb") as stream:
        process = subprocess.Popen([str(MAYA_PYTHON), str(ROOT/"load_sim.py"), "--seconds", "3600",
                                    "--vram-gb", str(vram_gb), "--stop-file", str(stop)],
                                   stdout=stream, stderr=subprocess.STDOUT,
                                   creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            deadline = time.monotonic()+90
            while time.monotonic() < deadline:
                if load_sample(process,log,vram_gb):
                    break
                time.sleep(.25)
            else:
                raise RuntimeError(f"Gaming load simulator never reported a ready load. See {log}.")
            yield lambda: load_sample(process,log,vram_gb)
        finally:
            stop.touch()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                if process.poll() is None:
                    try:
                        descendants = psutil.Process(process.pid).children(recursive=True)
                    except psutil.NoSuchProcess:
                        descendants = []
                    for child in reversed(descendants):
                        try:
                            child.terminate()
                        except psutil.NoSuchProcess:
                            pass
                    process.terminate()
                process.wait(timeout=5)


def save_result(output, result):
    pending = output/"result.pending.json"
    pending.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    pending.replace(output/"result.json")


def run_trials(a, result, voice, current_load=None):
    for name, text in LINES.items():
        split_modes = [False, True] if len(tts_clauses(text)) > 1 else [False]
        for take in range(a.repeats):
            order = split_modes if take % 2 == 0 else reversed(split_modes)
            for split in order:
                before = current_load() if current_load else None
                if current_load and not before:
                    raise RuntimeError("Gaming load sample was stale before synthesis")
                row = dict(line=name, chars=len(text), split=split, take=take,
                           **measure(voice,text,a.voice,split))
                if current_load:
                    after = current_load()
                    if not after:
                        raise RuntimeError("Gaming load sample was stale after synthesis")
                    row.update(load_before=before,load_after=after)
                result["rows"].append(row)
                save_result(a.output,result)
                print(json.dumps(row, ensure_ascii=False), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--load", action="store_true")
    p.add_argument("--preflight-only", action="store_true", help="Check host resources without starting Maya")
    p.add_argument("--load-vram-gib", type=float, default=6.0)
    p.add_argument("--voice", default="Ritvik")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--capacity", type=int, choices=(512,1024), default=512)
    p.add_argument("--inline-rows", type=int, choices=(32,64,128), default=64)
    p.add_argument("--allow-pagefile-growth", action="store_true",
                   help="Count growable pagefile capacity as commit headroom (recorded in the result)")
    a = p.parse_args()
    global ALLOW_PAGEFILE_GROWTH
    ALLOW_PAGEFILE_GROWTH = a.allow_pagefile_growth
    if a.repeats < 1 or not math.isfinite(a.load_vram_gib) or a.load_vram_gib <= 0:
        p.error("Repeats and simulated VRAM must be positive")
    a.output.mkdir(parents=True, exist_ok=False)
    result = dict(load_requested=a.load, status="starting", voice=a.voice,
                  capacity=a.capacity, inline_rows=a.inline_rows, rows=[])
    try:
        result["before_maya"] = check_headroom(9,8.5)
        if a.preflight_only:
            result["status"] = "preflight_passed"
            save_result(a.output,result)
            return
        with maya_server(a.output/"voice.log", capacity=a.capacity, inline_rows=a.inline_rows, precision=os.getenv("MAYA3_PRECISION","int8")) as port:
            voice = MayaVoice(port,a.capacity,None,a.inline_rows)
            try:
                if not sum(len(chunk) for chunk in voice.chunks("ठीक है।",a.voice)):
                    raise RuntimeError("Maya warm-up returned no audible data")
                result["status"] = "running"
                if a.load:
                    result["before_load"] = check_headroom(a.load_vram_gib+.75,a.load_vram_gib+.5)
                    with simulated_load(a.output,a.load_vram_gib) as current_load:
                        run_trials(a,result,voice,current_load)
                else:
                    run_trials(a,result,voice)
            finally:
                voice.close()
    except (Exception, KeyboardInterrupt) as error:
        result.update(status="failed", reason=str(error))
        save_result(a.output,result)
        if a.preflight_only:
            raise SystemExit(str(error)) from None
        raise
    summary = {}
    for r in result["rows"]:
        summary.setdefault(f"{r['line']}{'-split' if r['split'] else ''}", []).append(r["first_ms"])
    result["first_ms_median"] = {k: statistics.median(v) for k, v in summary.items()}
    result["status"] = "complete"
    save_result(a.output,result)
    print(json.dumps(result["first_ms_median"]))


if __name__ == "__main__":
    main()
