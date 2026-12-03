"""Measure frame timing and Windows resource use without fabricating missing counters."""
import argparse
import csv
import json
import math
from pathlib import Path
import shutil
import subprocess
import time
import uuid
import numpy as np
import psutil
from windows_metrics import GpuMemory, available_memory


class ResourceSampler:
    def __init__(self, pid, engine_pid=None):
        self.game = psutil.Process(pid)
        self.engine = psutil.Process(engine_pid) if engine_pid is not None else None
        self.engine_processes = {}
        self.game.cpu_percent()
        psutil.cpu_percent()
        self.gpu = GpuMemory()

    def sample(self):
        game_memory = self.game.memory_info()
        gpu = self.gpu.by_process()
        ram,commit = available_memory()
        row = dict(t=time.perf_counter(),game_working_set_mib=game_memory.rss/2**20,
                   game_private_mib=game_memory.private/2**20,game_cpu_percent=self.game.cpu_percent(),
                   system_cpu_percent=psutil.cpu_percent(),ram_free_gib=ram,commit_free_gib=commit)
        for category,by_pid in gpu.items():
            if self.game.pid in by_pid:
                row[f"game_gpu_{category}_mib"] = by_pid[self.game.pid]/2**20
        if self.engine is not None:
            active = {}
            working_set = private = cpu = 0.0
            try:
                processes = [self.engine,*self.engine.children(recursive=True)]
            except psutil.Error:
                processes = []
            for process in processes:
                cached = self.engine_processes.get(process.pid)
                if cached and cached == process:
                    process = cached
                try:
                    memory = process.memory_info()
                    cpu += process.cpu_percent()
                except psutil.Error:
                    continue
                active[process.pid] = process
                working_set += memory.rss/2**20
                private += memory.private/2**20
            self.engine_processes = active
            row.update(engine_tree_pids=sorted(active),engine_tree_working_set_mib=working_set,
                       engine_tree_private_mib=private,engine_tree_cpu_percent=cpu)
            for category,by_pid in gpu.items():
                values = [by_pid[pid] for pid in active if pid in by_pid]
                if values:
                    row[f"engine_tree_gpu_{category}_mib"] = sum(values)/2**20
        try:
            utility = subprocess.run(["nvidia-smi","--query-gpu=memory.used,utilization.gpu","--format=csv,noheader,nounits"],
                                     capture_output=True,text=True,timeout=2,creationflags=subprocess.CREATE_NO_WINDOW)
            if utility.returncode==0:
                row["gpu_global"] = utility.stdout.strip().splitlines()
        except (OSError,subprocess.SubprocessError):
            pass
        return row

    def close(self):
        self.gpu.close()


def measure(pid, seconds, out, presentmon=None, *, resource_only=False, engine_pid=None):
    if seconds <= 0:
        raise ValueError("Measurement duration must be positive")
    out.mkdir(parents=True,exist_ok=False)
    exe=presentmon or shutil.which("PresentMon.exe") or r"C:\Program Files\NVIDIA Corporation\FrameViewSDK\bin\PresentMon_x64.exe"
    started=time.perf_counter()
    csvpath=out/"frames.csv"
    args=[exe,"--process_id",str(pid),"--output_file",str(csvpath),"--timed",str(seconds),
          "--terminate_after_timed","--session_name","LiveDub-"+uuid.uuid4().hex[:10]]
    proc=None
    presentmon_error=None
    samples=[]
    with (out/"presentmon.log").open("w",encoding="utf-8") as log, (out/"samples.jsonl").open("x",encoding="utf-8",buffering=1) as journal:
        sampler=ResourceSampler(pid,engine_pid)
        try:
            game_name=sampler.game.name()
            if not resource_only:
                try:
                    proc=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
                except OSError as error:
                    presentmon_error=str(error)
                    log.write(presentmon_error+"\n")
            while time.perf_counter()-started<seconds and sampler.game.is_running():
                try:
                    row=sampler.sample()
                except psutil.NoSuchProcess:
                    break
                row["t"] -= started
                samples.append(row)
                journal.write(json.dumps(row)+"\n")
                time.sleep(1)
        finally:
            sampler.close()
            if proc is not None:
                try:
                    proc.wait(timeout=4)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    proc.wait(timeout=5)
    result=dict(pid=pid,game=game_name,samples=samples,resource_only=resource_only,
                presentmon_exit=proc.returncode if proc is not None else None,
                presentmon_error=presentmon_error,frame_statistics=None)
    if csvpath.exists():
        with csvpath.open(encoding="utf-8-sig") as f:
            rows=list(csv.DictReader(f))
        # Focus on the busiest swap chain. Do not mix launchers or overlay swap chains into FPS.
        from collections import Counter
        if rows:
            chain=Counter(r.get("SwapChainAddress") for r in rows).most_common(1)[0][0]
            times=[]
            for r in rows:
                if r.get("SwapChainAddress")!=chain:
                    continue
                try:
                    val=float(r.get("MsBetweenPresents") or r.get("FrameTime") or "")
                    if math.isfinite(val) and val>0:
                        times.append(val)
                except ValueError:
                    pass
            if len(times)>=100:
                slow=sorted(times,reverse=True)[:max(1,int(np.ceil(len(times)*.01)))]
                result["frame_statistics"]={"n":len(times),"mean_fps":1000/np.mean(times),"one_percent_low_fps":1000/np.mean(slow),
                                             "p99_frame_ms":float(np.percentile(times,99))}
    (out/"performance.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result["frame_statistics"]))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("pid",type=int)
    p.add_argument("output",type=Path)
    p.add_argument("--seconds",type=int,default=60)
    p.add_argument("--presentmon")
    p.add_argument("--resource-only",action="store_true",help="Measure resources without starting ETW capture")
    p.add_argument("--engine-pid",type=int,help="Also measure the engine and its child processes")
    a=p.parse_args()
    measure(a.pid,a.seconds,a.output,a.presentmon,resource_only=a.resource_only,engine_pid=a.engine_pid)

