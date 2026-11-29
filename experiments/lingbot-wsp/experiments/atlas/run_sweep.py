#!/usr/bin/env python3
"""Schedule resumable visits to the 50 fixed original-checkpoint baseline tasks.

Two workers use the historical receipt. Three or four workers require a
current receipt for that width, this GPU and this exact loopback process.
An expired or changed permit stops new visits while running visits finish.
A development reservation reduces later dispatches to one worker as active
visits finish, without interrupting their in-flight episodes.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, FIRST_COMPLETED, wait
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase2"))
import paired_eval as paired
from resume_expert_precheck import advance
import check_policy_interleave as interleave


def committed(run_root, task):
    return sum(1 for _ in (run_root / task / task / "rollouts").glob("*/episode.json"))


def task_endpoint(text):
    task, separator, count = text.rpartition(":")
    if not separator or not task or not count.isascii() or not count.isdecimal() or not 1 <= int(count) <= 100:
        raise argparse.ArgumentTypeError("Use TASK:COUNT with an absolute count from 1 to 100")
    return task, int(count)


def development_lane_in_use(output):
    reservations = (
        ("microwave_pilot_supervisor.pid", b"/collect_microwave_pilot.py"),
        ("bottle_phase_replay.pid", b"/capture_bottle_phase_replays.py"),
        ("bottle_visual_probe.pid", b"/probe_bottle_vision.py"),
        ("bottle_targeted_trial.pid", b"/recapture_one_known_bottle_trial.py"),
        ("bottle_targeted_diverse_trial.pid", b"/recapture_one_known_diverse_trial.py"),
        ("bottle_observed_trace_replay.pid", b"/replay_observed_bottle_trace.py"),
        ("bottle_observed_seed_recapture.pid", b"/recapture_observed_bottle_seeds.py"),
        ("bottle_targeted_visual_probe.pid", b"/probe_bottle_vision.py"),
        ("bottle_development.pid", b"/collect_bottle_development.py"),
        ("bottle_development_visual_probe.pid", b"/probe_bottle_vision.py"),
        ("bottle_wrist_intervention.pid", b"/probe_bottle_wrist_intervention.py"),
        ("bottle_q1_token_swap.pid", b"/probe_bottle_q1_token_swap.py"),
        ("bottle_action_expert_probe.pid", b"/probe_phase.py"),
        ("alarmclock_original_development.pid", b"/collect_alarmclock_paired_original.py"),
        ("bottle_precontact_geometry.pid", b"/replay_bottle_precontact_geometry.py"),
        ("bottle_weight_edit_trial.pid", b"/run_bottle_edit_trial.py"),
        ("bottle_weight_candidate_server.pid", b"/paired_eval.py"),
    )
    for marker, script in reservations:
        try:
            pid = int((output / marker).read_text())
            cmdline = (Path("/proc") / str(pid) / "cmdline").read_bytes().split(b"\0")
        except (OSError, ValueError):
            continue
        if any(arg.endswith(script) for arg in cmdline):
            return True
    return False


def run_visit(runtime, output, task, quota):
    run_root = output / "runs"
    before = committed(run_root, task)
    started = time.monotonic()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    log_dir = output / "visits"
    log = log_dir / f"{task}_{before:03d}_{stamp}.log"
    env = {**os.environ, "OMP_NUM_THREADS": "4", "PYTHONHASHSEED": "0"}
    task_run = run_root / task
    command = [sys.executable, "-u", str(Path(__file__).with_name("run_baseline.py")),
               "--lingbot-root", str(runtime / "lingbot-vla"), "--robotwin-root", str(runtime / "RoboTwin"),
               "--output-dir", str(task_run), "--task", task]
    with log.open("wb") as output_log:
        for retry in range(3):
            remaining = before + quota - committed(run_root, task)
            status = subprocess.run([*command, "--max-new", str(remaining)], env=env,
                                    stdout=output_log, stderr=subprocess.STDOUT).returncode
            if status == 0 or retry == 2 or not (task_run / "run.json").is_file() or not advance(task_run, task):
                break
    return {"task": task, "before": before, "after": committed(run_root, task), "returncode": status,
            "new_quota": quota, "elapsed_s": round(time.monotonic() - started, 3),
            "log": str(log.relative_to(output)), "started_utc": stamp}


def sweep(args):
    if type(args.workers) is not int or args.workers not in (1, 2, 3, 4):
        raise ValueError("requested worker count exceeds supported limits")
    runtime = args.runtime_root.resolve()
    output = runtime / "failure_atlas"
    run_root = output / "runs"
    (output / "visits").mkdir(parents=True, exist_ok=True)
    workers = args.workers
    if workers > 1 and development_lane_in_use(output):
        print("An active development collection leaves one verified lane for the Atlas", flush=True)
        workers = 1
    if workers == 2:
        receipt = json.loads((output / "policy_interleave.json").read_text())
        gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"], text=True).strip()
        if (not receipt.get("all_equal") or receipt["model_sha256"] != paired.SOURCE_SHA
                or receipt["gpu_uuid"].removeprefix("GPU-") != gpu.removeprefix("GPU-")):
            raise ValueError("Concurrent simulation requires verified independent fixed-input policy replies")
    catalog = paired.task_catalog(runtime / "RoboTwin")
    excluded = getattr(args, "exclude_task", None) or []
    task_targets = getattr(args, "task_target", None) or []
    absolute_ceilings = dict(task_targets)
    if len(absolute_ceilings) != len(task_targets):
        raise ValueError("Absolute task endpoints must be distinct")
    if len(set(excluded)) != len(excluded) or not set(excluded) <= set(catalog):
        raise ValueError("Exclude only distinct official tasks from the current sweep")
    chosen = list(absolute_ceilings) or getattr(args, "task", None) or [task for task in catalog if task not in excluded]
    if len(set(chosen)) != len(chosen) or not set(chosen) <= set(catalog):
        raise ValueError("Select distinct official tasks for a bounded sweep")
    per_task_limit = getattr(args, "per_task_new_limit", None)
    reference = paired.load_phase1(Path(__file__).resolve().parents[1] / "phase1/phase1_eval.py")
    lease = time.monotonic() + args.max_active_seconds if args.max_active_seconds else float("inf")
    target_total = getattr(args, "target_total", None)
    stop_file = getattr(args, "stop_file", None)
    completed = 0
    skipped = set()
    pending = {}
    permit_error = None
    stop_requested = False
    lock = output / "scheduler"
    lock.mkdir(exist_ok=True)
    with reference.run_lock(lock), ThreadPoolExecutor(max_workers=workers) as pool:
        permit = None
        if workers >= 3:
            four = workers == 4
            if four and not hasattr(interleave, "validate_four"):
                raise ValueError("Four workers require the width-four interleave validator")
            permit_path = output / (interleave.FOUR_RECEIPT if four else interleave.THREE_RECEIPT)
            permit = json.loads(permit_path.read_text())
            validate = interleave.validate_four if four else interleave.validate_three
            validate(permit, runtime / "lingbot-vla", interleave.POLICY_PORT, reference)
        counts = {task: committed(run_root, task) for task in catalog}
        requested = max(0, target_total - sum(counts.values())) if target_total is not None else args.max_new_total
        ceilings = absolute_ceilings or {
            task: min(100, counts[task] + per_task_limit) if per_task_limit else 100 for task in chosen}
        if absolute_ceilings and (target_total is None or any(counts[t] > n for t, n in ceilings.items())
                                  or sum(n - counts[t] for t, n in ceilings.items()) != requested):
            raise ValueError("Absolute task endpoints do not match the committed Atlas and cumulative target")
        worker_limit = workers

        def report_progress():
            reference.atomic_json(output / "sweep_progress.json", {
                "updated_utc": reference.timestamp(), "committed_this_sweep": completed,
                "official_scored_counts": counts, "official_target": 5000, "deferred_tasks": sorted(skipped),
                "requested_workers": args.workers, "active_worker_limit": max(worker_limit, len(pending)),
                "sweep_target_total": target_total, "scheduler_pid": os.getpid(), "permit_error": permit_error,
                "excluded_from_dispatch": excluded,
                "stop_requested": stop_requested,
            })

        report_progress()
        while True:
            if worker_limit > 1 and development_lane_in_use(output):
                worker_limit = 1
                print("Existing baseline visits will drain to one verified lane for Development", flush=True)
                report_progress()
            if not stop_requested and stop_file is not None and stop_file.exists():
                stop_requested = True
                print("Stop requested. Existing baseline visits will finish without admitting more", flush=True)
                report_progress()
            running = {task for task, _ in pending.values()}
            remaining = requested - completed - sum(quota for _, quota in pending.values())
            candidates = sorted((t for t in chosen if t not in running | skipped and counts[t] < ceilings[t]),
                                key=lambda t: (counts[t], t))
            slots = max(0, worker_limit - len(pending))
            if (worker_limit >= 3 and permit is not None and not permit_error and not stop_requested
                    and candidates and slots and remaining > 0 and time.monotonic() < lease):
                try:
                    interleave.require(json.loads(permit_path.read_text()) == permit, "three-worker permit changed on disk")
                    interleave.check_live_listener(permit, interleave.POLICY_PORT)
                    interleave.require(len(interleave.loopback_sockets(interleave.POLICY_PORT, "01")) <= len(pending),
                                       "additional clients would exceed the verified policy client limit")
                except (OSError, ValueError, KeyError, TypeError) as error:
                    permit_error = str(error)
                    print(f"Stopped scheduling new {worker_limit}-worker visits: {permit_error}", flush=True)
            scheduled = [] if permit_error or stop_requested else candidates[:slots]
            for task in scheduled:
                if stop_file is not None and stop_file.exists():
                    stop_requested = True
                    report_progress()
                    break
                if remaining <= 0 or time.monotonic() >= lease:
                    break
                quota = min(remaining, args.visit_size, ceilings[task] - counts[task])
                print(f"baseline_visit {task} current={counts[task]} new={quota}", flush=True)
                pending[pool.submit(run_visit, runtime, output, task, quota)] = (task, quota)
                remaining -= quota
            if not pending:
                break
            done, _ = wait(tuple(pending), return_when=FIRST_COMPLETED)
            for item in done:
                task, _ = pending.pop(item)
                result = item.result()
                counts[task] = result["after"]
                completed += result["after"] - result["before"]
                if result["returncode"]:
                    skipped.add(task)
                with (output / "sweep_visits.jsonl").open("a", encoding="utf-8") as records:
                    records.write(json.dumps(result) + "\n")
                report_progress()
                print(f"baseline_commit {task} n={counts[task]} completed_this_sweep={completed} rc={result['returncode']}", flush=True)
    return int(bool(skipped or permit_error or stop_requested))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-root", type=Path, default=Path("/content/lingbot_v1_wsp"))
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument("--max-new-total", type=int)
    scope.add_argument("--target-total", type=int, choices=range(1, 5001), metavar="1..5000",
                       help="Resume a cumulative official target without restarting the previous quota")
    parser.add_argument("--visit-size", type=int, default=5)
    parser.add_argument("--workers", type=int, default=1, choices=(1, 2, 3, 4))
    parser.add_argument("--max-active-seconds", type=int)
    parser.add_argument("--stop-file", type=Path, help="Stop admitting visits when this sentinel is created")
    dispatch = parser.add_mutually_exclusive_group()
    dispatch.add_argument("--task", action="append", help="Limit this visit to a fixed official task subset")
    dispatch.add_argument("--exclude-task", action="append",
                          help="Defer an official task without removing its episodes from the cumulative target")
    dispatch.add_argument("--task-target", type=task_endpoint, action="append",
                          help="Run to this TASK:COUNT endpoint without excluding other tasks from the global tally")
    parser.add_argument("--per-task-new-limit", type=int, help="Cap new commits per chosen task for this visit")
    args = parser.parse_args()
    if ((args.max_new_total is not None and args.max_new_total <= 0) or not 1 <= args.visit_size <= 100
            or (args.max_active_seconds is not None and args.max_active_seconds <= 0)
            or (args.per_task_new_limit is not None and not 1 <= args.per_task_new_limit <= 100)):
        parser.error("Specify positive bounds for the authorized survey visit")
    if args.target_total is not None and (args.task or args.per_task_new_limit is not None):
        parser.error("A cumulative target covers the official task catalog")
    if args.task_target and args.target_total is None:
        parser.error("Absolute task endpoints require --target-total")
    raise SystemExit(sweep(args))
