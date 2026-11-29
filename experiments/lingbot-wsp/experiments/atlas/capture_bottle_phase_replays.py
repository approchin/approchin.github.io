#!/usr/bin/env python3
"""Recapture previously scored original bottle trajectories for matched analysis."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

from audit_capture import audit
from resume_expert_precheck import advance
from summarize import CHECKPOINT_SHA, read_object, require, write_report

BOTTLE_TASKS = ("pick_dual_bottles", "pick_diverse_bottles")
QUERY_INDICES = (0, 1, 2, 3)
ORIGINAL_N = 8


def reserve_lane(runtime, deadline, marker_name="bottle_phase_replay.pid"):
    atlas = runtime / "failure_atlas"
    proof = read_object(atlas / "policy_interleave.json")
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"], text=True).strip()
    require(proof["all_equal"] is True and proof["model_sha256"] == CHECKPOINT_SHA
            and proof["gpu_uuid"].removeprefix("GPU-") == gpu.removeprefix("GPU-"),
            "Development shares only the verified original policy on the same GPU")
    with (atlas / marker_name).open("x") as marker:
        marker.write(f"{os.getpid()}\n")
    while time.monotonic() < deadline:
        schedulers = []
        for process in Path("/proc").iterdir():
            if not process.name.isdecimal():
                continue
            try:
                commands = (process / "cmdline").read_bytes().split(b"\0")
            except OSError:
                continue
            if b"--workers" in commands and any(arg.endswith(b"/run_sweep.py") for arg in commands):
                schedulers.append((int(process.name), int(commands[commands.index(b"--workers") + 1])))
        if not schedulers or (len(schedulers) == 1 and schedulers[0][1] == 1):
            return
        progress = atlas / "sweep_progress.json"
        if progress.is_file() and len(schedulers) == 1:
            state = read_object(progress)
            if state.get("scheduler_pid") == schedulers[0][0] and state.get("active_worker_limit") == 1:
                return
        time.sleep(10)
    raise TimeoutError("Existing baseline workers retain their allocation")


def episodes(path, task):
    return sorted((path / task / "rollouts").glob("*/episode.json"))


def replay(runtime, tasks, deadline):
    reserve_lane(runtime, deadline)
    print("Verified one observed-trajectory Development lane", flush=True)
    atlas = runtime / "failure_atlas"
    original = atlas / "runs"
    work = atlas / "bottle_phase_replays"
    work.mkdir(exist_ok=False)
    source = Path(__file__).resolve().parent
    visits = []
    for task in tasks:
        input_run = original / task
        captured = work / task
        reference = {read_object(row)["actual_seed"] for row in episodes(input_run, task)[:ORIGINAL_N]}
        require(len(reference) == ORIGINAL_N, f"{task} does not have the observed eight-case reference")
        arguments = [sys.executable, "-u", str(source / "capture_specialty.py"),
                     "--lingbot-root", str(runtime / "lingbot-vla"), "--robotwin-root", str(runtime / "RoboTwin"),
                     "--output-dir", str(captured), "--task", task, "--diagnostic-run-seed", "31",
                     "--diagnostic-tag", "observed_bottle_left_grasp_phase_replay", "--max-new", "1"]
        for query in QUERY_INDICES:
            arguments.extend(("--capture-chunk", str(query)))
        before = 0
        while before < ORIGINAL_N and time.monotonic() < deadline:
            with (work / f"{task}.log").open("ab") as log:
                rc = subprocess.run(arguments, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT).returncode
            rows = episodes(captured, task)
            seeds = {read_object(row)["actual_seed"] for row in rows}
            entry = {"task": task, "before": before, "after": len(rows), "returncode": rc}
            visits.append(entry)
            if seeds - reference:
                entry["status"] = "replayed_scene_outside_reference_prefix"
                break
            if rc == 0 and len(rows) == before + 1:
                entry["status"] = "committed"
                before = len(rows)
                continue
            if rc and (captured / "run.json").is_file() and advance(captured, task):
                entry["status"] = "verified_expert_pregrasp_rejected"
                before = len(rows)
                continue
            entry["status"] = "incomplete_preserve_latest_checkpoint"
            break
    available = [task for task in tasks if episodes(work / task, task)]
    receipt = {"schema": "lingbot-bottle-phase-recapture-v1", "native_replay_tasks": tasks,
               "capture_queries": QUERY_INDICES, "expected_observed_scenes_per_task": ORIGINAL_N,
               "visits": visits}
    write_report(receipt, work / "collection_receipt.json")
    if available:
        measurements, _ = audit(original, work, available)
        write_report(measurements, work / "matched_queries.json")
        print("Bottle native captures checked", measurements["exact_queries"], "of", measurements["saved_queries"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-root", type=Path, required=True)
    parser.add_argument("--task", choices=BOTTLE_TASKS, action="append", required=True)
    cli = parser.parse_args()
    require(len(set(cli.task)) == len(cli.task), "Select each observed task once")
    replay(cli.runtime_root.resolve(), cli.task, time.monotonic() + 2400)
