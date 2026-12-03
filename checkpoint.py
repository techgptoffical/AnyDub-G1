"""Summarize the current working tree and an optional run without including dialogue or logs."""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parent


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, encoding="utf-8").splitlines()


def run_progress(path):
    stages = Counter()
    end_states = Counter()
    first = last = None
    underruns = 0
    with path.open("rb") as stream:
        for line in stream:
            if not line.endswith(b"\n"):
                break
            event = json.loads(line)
            stage = event["stage"]
            if first is None:
                first = event["t"]
            last = event["t"]
            stages[stage] += 1
            if stage in ("completed","analyzed","failed"):
                end_states[event["id"]] += 1
            if stage == "completed":
                underruns += event.get("underruns",0)
    return {
        "trace": str(path.resolve()),
        "trace_elapsed_s": round(last-first,3) if first is not None else None,
        "stages": dict(stages),
        "underruns": underruns,
        "duplicate_terminal_ids": sum(n>1 for n in end_states.values()),
        "drained": bool(stages["drained"]),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--trace", type=Path)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    snapshot = {"commit":git("rev-parse","HEAD")[0],"working_tree":git("status","--short")}
    if args.trace:
        snapshot["run"] = run_progress(args.trace)
    if args.output:
        with args.output.open("x",encoding="utf-8") as output:
            json.dump(snapshot,output,indent=2)
            output.write("\n")
    else:
        print(json.dumps(snapshot,indent=2))
