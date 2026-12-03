"""Does VRAM oversubscription explain Maya's 3.2 s first audio in GTA V (evidence/gta5-live-3)?

Stages, all in one run with the same voice and lines:
  A  Maya alone
  B  Maya + Gemma 4 E4B translator (llama.cpp, PLE on CPU)
  C  Maya + Gemma + simulated game holding --sim-vram-gib (load_sim.py), deliberately NOT headroom-checked
At each stage: Maya first-chunk ms / RTF per line, Gemma translation ms, and per-process GPU dedicated vs
shared memory (Windows PDH). Shared usage of the Maya process is the eviction signature.

  vram_pressure_bench.py OUT [--sim-vram-gib 5] [--repeats 3]
"""
import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import time

import psutil

from dub_mt import DubMT
from fetch_models import ROOT
from maya_voice import MAYA_PYTHON, MayaVoice, maya_server
from veena import server
from voice_load_bench import LINES, measure
from windows_metrics import GpuMemory, growable_commit_headroom

GEMMA = ROOT / "assets/mt-llm/gemma-4-E4B-it-Q4_K_M.gguf"
MT_LINES = [("Ally (male)", "Wait for me by the bridge"), ("Ally (female)", "Keep your voice down they can hear us"),
            ("Villain (male)", "You really thought you could run from me")]


def tree(pid):
    try:
        p = psutil.Process(pid)
        return {pid, *(c.pid for c in p.children(recursive=True))}
    except psutil.Error:
        return {pid}


def find_pids(fragment):
    found = set()
    for p in psutil.process_iter(["pid", "cmdline"]):
        if any(fragment in (a or "") for a in (p.info["cmdline"] or [])):
            found.add(p.info["pid"])
    return found


def gpu_snapshot(gpu, groups):
    data = gpu.by_process()
    out = {}
    for name, pids in groups.items():
        out[name] = {kind: round(sum(v for pid, v in data.get(kind, {}).items() if pid in pids) / 2**30, 3)
                     for kind in ("dedicated", "shared")}
    total = {kind: round(sum(data.get(kind, {}).values()) / 2**30, 3) for kind in ("dedicated", "shared")}
    out["all_processes"] = total
    return out


def stage(name, voice, mt, gpu, groups, repeats, result, idle_s=0.0):
    rows = []
    t0 = time.perf_counter()
    for take in range(repeats):
        for line, text in LINES.items():
            time.sleep(idle_s)  # gameplay-like silence before each line (eviction happens while Maya idles)
            rows.append(dict(stage=name, line=line, take=take, idle_s=idle_s, **measure(voice, text, "Ritvik", False)))
        if mt:
            for speaker, english in MT_LINES:
                t = time.perf_counter()
                hindi = mt.translate(english, "", speaker)
                rows.append(dict(stage=name, line="mt", take=take, mt_ms=1000 * (time.perf_counter() - t), hindi=hindi))
    snap = gpu_snapshot(gpu, groups())
    summary = dict(gpu_gib=snap, window=(t0, time.perf_counter()),
                   maya_first_ms_median={l: statistics.median(r["first_ms"] for r in rows if r["line"] == l) for l in LINES},
                   maya_rtf_median=statistics.median(r["rtf"] for r in rows if "rtf" in r))
    if mt:
        summary["mt_ms_median"] = statistics.median(r["mt_ms"] for r in rows if r["line"] == "mt")
    result["stages"][name] = dict(summary=summary, rows=rows)
    print(name, json.dumps(summary, ensure_ascii=False), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--sim-vram-gib", type=float, default=5.0)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--idle-s", type=float, default=3.0)
    p.add_argument("--warm-interval", type=float, default=0.5)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    growable, current = growable_commit_headroom()
    result = dict(sim_vram_gib=a.sim_vram_gib, commit_growable_gib=growable, commit_current_gib=current, stages={})
    gpu = GpuMemory()
    sim = None
    try:
        with maya_server(a.output / "voice.log", capacity=512, inline_rows=64, precision=os.getenv("MAYA3_PRECISION", "int8")) as port:
            voice = MayaVoice(port, 512, None, 64)
            list(voice.chunks("ठीक है।", "Ritvik"))
            maya = lambda: set().union(*(tree(pid) for pid in find_pids("maya_host.py") | find_pids("maya3.server"))) or set()
            groups = lambda: {"maya": maya(), "translator": set().union(*(tree(x) for x in find_pids("llama-server") | find_pids(str(GEMMA)))) if (find_pids("llama-server") or find_pids(str(GEMMA))) else set(),
                              "simulator": tree(sim.pid) if sim else set()}
            stage("A_maya_only", voice, None, gpu, groups, a.repeats, result)
            with server(a.output / "translator.log", GEMMA, ("-ot", "per_layer_token_embd=CPU")) as url:
                mt = DubMT(url, "gemma-4-e4b")
                mt.translate("Warm up.")
                stage("B_maya_gemma", voice, mt, gpu, groups, a.repeats, result)
                log = (a.output / "load_sim.jsonl").open("w")
                sim = subprocess.Popen([str(MAYA_PYTHON), str(ROOT / "load_sim.py"), "--seconds", "3600",
                                        "--vram-gb", str(a.sim_vram_gib)], stdout=log, stderr=subprocess.STDOUT,
                                       creationflags=subprocess.CREATE_NO_WINDOW)
                time.sleep(20)
                if sim.poll() is not None:
                    raise RuntimeError(f"simulator exited {sim.returncode}; see load_sim.jsonl")
                stage("C_maya_gemma_game", voice, mt, gpu, groups, a.repeats, result, idle_s=a.idle_s)
                voice.keep_warm(a.warm_interval)
                stage("D_maya_gemma_game_keepwarm", voice, mt, gpu, groups, a.repeats, result, idle_s=a.idle_s)
                result["keep_warm"] = dict(interval_s=a.warm_interval, **voice.warm_stats)
                print("keep_warm", json.dumps(result["keep_warm"]), flush=True)
                sim_rows = [json.loads(l) for l in (a.output / "load_sim.jsonl").read_text().splitlines() if l.startswith("{")]
                for key in ("C_maya_gemma_game", "D_maya_gemma_game_keepwarm"):
                    lo, hi = result["stages"][key]["summary"]["window"]
                    fps = [r["fps"] for r in sim_rows if lo <= r["t"] <= hi]
                    gpu_ms = [r["gpu_ms"] for r in sim_rows if lo <= r["t"] <= hi]
                    result["stages"][key]["summary"]["simulator"] = dict(
                        fps_min=min(fps), fps_median=statistics.median(fps), fps_samples=len(fps),
                        gpu_ms_median=statistics.median(gpu_ms), gpu_ms_max=max(gpu_ms))
                    print(key, "simulator", json.dumps(result["stages"][key]["summary"]["simulator"]), flush=True)
            voice.close()
    except Exception as ex:
        result["failure"] = repr(ex)
        raise
    finally:
        if sim and sim.poll() is None:
            for c in psutil.Process(sim.pid).children(recursive=True):
                c.terminate()
            sim.terminate()
            sim.wait(10)
        gpu.close()
        (a.output / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
