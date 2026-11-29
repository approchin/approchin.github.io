#!/usr/bin/env python3
"""Measure two and three workers on the same fixed official task mix."""

import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

from check_policy_interleave import THREE_RECEIPT
from run_sweep import committed
from summarize import require, write_report


TASKS = ("place_mouse_pad", "place_object_scale", "place_fan", "place_burger_fries",
         "place_cans_plasticbox", "stack_blocks_three")
PER_TASK = 2


def measure(runtime, output, workers):
    runs = runtime / "failure_atlas/runs"
    visits = runtime / "failure_atlas/sweep_visits.jsonl"
    offset = visits.stat().st_size if visits.is_file() else 0
    before = {task: committed(runs, task) for task in TASKS}
    command = [sys.executable, "-u", str(Path(__file__).with_name("run_sweep.py")),
               "--runtime-root", str(runtime), "--max-new-total", str(PER_TASK * len(TASKS)),
               "--workers", str(workers), "--visit-size", str(PER_TASK), "--per-task-new-limit", str(PER_TASK),
               "--max-active-seconds", "1000"]
    for task in TASKS:
        command.extend(("--task", task))
    gpu = []
    log = output / f"workers_{workers}.log"
    start = time.monotonic()
    with log.open("xb") as handle:
        process = subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        while process.poll() is None:
            metrics = subprocess.run(["nvidia-smi", "--query-gpu=memory.free,utilization.gpu",
                                      "--format=csv,noheader,nounits"], capture_output=True, text=True)
            if metrics.returncode == 0:
                fields = metrics.stdout.strip().split(",")
                if len(fields) == 2 and all(x.strip().isdigit() for x in fields):
                    gpu.append([int(x) for x in fields])
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                continue
    elapsed = time.monotonic() - start
    counts = {task: committed(runs, task) - before[task] for task in TASKS}
    records = []
    if visits.is_file():
        with visits.open("rb") as handle:
            handle.seek(offset)
            records = [json.loads(line) for line in handle if line.strip()]
    return {"workers": workers, "new_official_episodes_by_task": counts, "wall_seconds": elapsed,
            "official_episodes_per_minute": sum(counts.values()) * 60 / elapsed,
            "complete_fixed_mix": process.returncode == 0 and all(n == PER_TASK for n in counts.values()),
            "completed_visits": records, "returncode": process.returncode, "gpu_samples": len(gpu),
            "min_free_gpu_mib": min(row[0] for row in gpu) if gpu else None,
            "median_gpu_util_pct": statistics.median(row[1] for row in gpu) if gpu else None}


def run(runtime, output, samples):
    output.mkdir(parents=True)
    report = {"schema": "wsp-atlas-worker-calibration-v1", "tasks": TASKS, "new_per_task": PER_TASK,
              "fairness": "Same task quotas in each mode; each mode consumes distinct consecutive official seeds."}
    report["two_workers"] = measure(runtime, output, 2)
    write_report(report, output / "worker_calibration.json")
    permit = runtime / "failure_atlas" / THREE_RECEIPT
    verify = [sys.executable, str(Path(__file__).with_name("check_policy_interleave.py")),
              "--lingbot-root", str(runtime / "lingbot-vla"), "--sample", *(str(s) for s in samples),
              "--output", str(permit)]
    with (output / "three_client_proof.log").open("xb") as log:
        status = subprocess.run(verify, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL).returncode
    report["three_client_proof_status"] = status
    if status == 0:
        report["three_workers"] = measure(runtime, output, 3)
        slower, faster = report["two_workers"], report["three_workers"]
        if slower["complete_fixed_mix"] and faster["complete_fixed_mix"]:
            report["throughput_ratio_three_to_two"] = faster["official_episodes_per_minute"] / slower["official_episodes_per_minute"]
    report["runtime"] = str(runtime)
    report["rate_sample_interval_s"] = 5
    write_report(report, output / "worker_calibration.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample", type=Path, nargs=3, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), "Choose a new calibration evidence directory")
    os.environ.setdefault("PYTHONHASHSEED", "0")
    run(args.runtime_root.resolve(), args.output.resolve(), [s.resolve(strict=True) for s in args.sample])
