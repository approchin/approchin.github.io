#!/usr/bin/env python3
"""Recapture the first eight observed cases of each original bottle task.

Supply stopped prior capture roots in preference order. Verified consecutive
rollouts can be copied into a new Development root. Each live invocation starts
at the next original effective seed, keeps official expert screening and
scoring, and stops before any other candidate can initialize. Early successes
require only the queries they originally reached.

Use --prepare-only to import and verify the available prefix without running
the simulator. For the companion visual probe, put the new output root directly
under the runtime's failure_atlas directory. matched_queries.json appears only
when both eight-case prefixes have passed exact verification.
"""

import argparse
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

import numpy as np

from audit_capture import EPISODE_FIELDS, matches_commands, replay, timeline
from capture_bottle_phase_replays import BOTTLE_TASKS, ORIGINAL_N, QUERY_INDICES, reserve_lane
from capture_specialty import baseline, install_capture
from split_manifest import file_digest
from summarize import (DEFAULT_CATALOG, INITIAL_SEED, INPUT_HASH_KEYS, SEED_BLOCK_SIZE, digest_json, integer,
                       is_sha256, official_tasks, read_object, receipt_status, require, run_protocol, write_report)


HERE = Path(__file__).resolve().parent
SCHEMA = "wsp-observed-bottle-seed-recapture-v1"
TAG = "observed_bottle_left_grasp_phase_replay"
MARKER = "bottle_observed_seed_recapture.pid"


class OffPlanSetup(BaseException):
    """Leave the official loop before an unexpected scene reaches setup."""


class StopReplay(Exception):
    """Preserve a failed or unmatched expected replay for review."""


def paths_for(run, task):
    return sorted((run / task / "rollouts").glob("*/episode.json"))


def expected_run(original_run, task, catalog):
    original, _, _ = run_protocol(original_run, catalog)
    require(original["tasks"] == [task], "the original run has a different task")
    return {**original, "specialty_diagnostic": TAG, "saved_query_indices": list(QUERY_INDICES),
            "specialty_capture_sha256": file_digest(HERE / "capture_specialty.py")}


def make_plan(original_root):
    catalog = set(official_tasks(DEFAULT_CATALOG))
    cases, protocols = {}, {}
    for task in BOTTLE_TASKS:
        run = original_root / task
        protocols[task] = expected_run(run, task, catalog)
        paths = paths_for(run, task)[:ORIGINAL_N]
        require(len(paths) == ORIGINAL_N, f"missing eight committed original cases for {task}")
        requested = INITIAL_SEED
        cases[task] = []
        for index, path in enumerate(paths):
            episode = read_object(path)
            seed = episode["actual_seed"]
            require(episode["task"] == task and integer(episode["episode_index"], index, index)
                    and episode["requested_seed"] == requested
                    and integer(seed, requested, min(requested + 199, INITIAL_SEED + SEED_BLOCK_SIZE - 1))
                    and type(episode["official_success"]) is bool,
                    f"invalid original observed sequence for {task} at index {index}")
            cases[task].append((path, episode))
            requested = seed + 1
    plan = {"schema": SCHEMA, "original_root": str(original_root), "query_indices": list(QUERY_INDICES), "tasks": {
        task: {"protocol_sha256": digest_json(protocols[task]), "scenes": [
            {"episode_index": e["episode_index"], "requested_seed": e["requested_seed"], "actual_seed": e["actual_seed"],
             "original_episode_sha256": file_digest(p)} for p, e in cases[task]]} for task in BOTTLE_TASKS}}
    return plan, cases, protocols


def exact_case(original_run, original_path, capture_run, capture_path):
    original = read_object(original_path)
    seen = read_object(capture_path)
    identity = (*EPISODE_FIELDS, "requested_seed", "run_seed", "policy_queries", "initial_head_rgb_sha256")
    require(all(original[key] == seen[key] for key in identity) and type(seen["official_success"]) is bool,
            "the replay differs from the original scene, instruction or official outcome")
    for run, path, episode in ((original_run, original_path, original), (capture_run, capture_path, seen)):
        for field, name in (("video", "video.mp4"), ("trajectory", "trajectory.jsonl")):
            artifact = path.parent / name
            require(episode[field] == str(artifact.relative_to(run)) and artifact.is_file() and artifact.stat().st_size > 0,
                    "unavailable committed video or executed action trace")
    before, original_actions = timeline(original_path)
    after, recaptured_actions = timeline(capture_path)
    steps = seen["timesteps"]
    count = (steps + replay.ACTION_STEPS - 1) // replay.ACTION_STEPS
    require(steps > 0 and seen["policy_queries"] == count and set(before) == set(after) == set(range(count))
            and set(original_actions) == set(recaptured_actions) == set(range(steps)), "incomplete original or recorded query timeline")
    expected_chunks = set(QUERY_INDICES) & before.keys()
    snapshots = {p.name for p in (capture_path.parent / "observations").glob("chunk_*.npz")}
    require(snapshots == {f"chunk_{chunk:03d}.npz" for chunk in expected_chunks}, "missing or extra captured query tensors")
    row = {"task": seen["task"], "actual_seed": seen["actual_seed"], "official_success": seen["official_success"],
           "episode_metadata_matched": True, "queries": []}
    for chunk in sorted(expected_chunks):
        original_query, query = before[chunk], after[chunk]
        inputs = query["input_sha256"]
        noise = query["noise"]
        require(original_query["input_sha256"] == inputs and original_query["noise"] == noise
                and set(inputs) == INPUT_HASH_KEYS and all(is_sha256(value) for value in inputs.values()),
                f"Q{chunk} camera, joint state or BF16 noise differs")
        flow_seed = baseline.paired.derived_seed("flow", seen["task"], seen["actual_seed"], chunk)
        require(integer(noise.get("seed"), flow_seed, flow_seed) and noise.get("dtype") == "torch.bfloat16"
                and noise.get("shape") == [1, replay.ACTION_STEPS, 75] and is_sha256(noise.get("sha256")),
                f"Q{chunk} lacks valid BF16 flow evidence")
        snapshot = capture_path.parent / "observations" / f"chunk_{chunk:03d}.npz"
        _, commands, _ = replay.load_observation(replay.Recording(snapshot, seen, query), np)
        first = query["timestep"]
        end = min(first + replay.ACTION_STEPS, steps)
        require(matches_commands([original_actions[i] for i in range(first, end)], commands)
                and matches_commands([recaptured_actions[i] for i in range(first, end)], commands),
                f"Q{chunk} executed actions differ")
        row["queries"].append({"chunk_index": chunk, "timestep": first, "executed_commands": end - first,
                               "input_and_noise_matched": True, "executed_commands_matched": True, "exact": True,
                               "input_sha256": inputs, "noise_sha256": noise["sha256"], "snapshot_sha256": file_digest(snapshot)})
    return row


def source_runs(roots, task, protocol):
    sources = []
    for root in roots:
        run = root if root.name == task and (root / "run.json").is_file() else root / task
        if (run / "run.json").is_file():
            require(read_object(run / "run.json")["protocol"] == protocol and receipt_status(run, protocol) == "matched",
                    f"incompatible capture protocol or policy receipt in {run}")
            sources.append(run)
    return sources


def tree_digests(directory):
    files = {}
    for path in directory.rglob("*"):
        require(not path.is_symlink() and (path.is_dir() or path.is_file()), "unexpected special entry in immutable rollout")
        if path.is_file():
            files[path.relative_to(directory)] = file_digest(path)
    return files


def copy_durable_rollout(source, output):
    require(not output.exists(), "refusing to replace an existing replay rollout")
    require(not source.is_symlink(), "unexpected symlink in immutable rollout")
    inventory = tree_digests(source)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".observed-bottle-import-", dir=output.parent) as scratch:
        staged = Path(scratch) / output.name
        shutil.copytree(source, staged)
        require(tree_digests(staged) == inventory, "an immutable rollout changed while being copied")
        staged.rename(output)


def init_task(output, sources):
    if output.is_dir():
        return
    require(sources, "provide an audited capture run to initialize its exact protocol")
    with tempfile.TemporaryDirectory(prefix=".observed-bottle-run-", dir=output.parent) as scratch:
        staged = Path(scratch) / output.name
        staged.mkdir()
        for name in ("run.json", "server-source.json"):
            require(not (sources[0] / name).is_symlink(), "unexpected symlink in capture receipt")
            shutil.copy2(sources[0] / name, staged / name)
        staged.rename(output)


def verified_prefix(original, output, task, cases):
    paths = paths_for(output, task)
    require(len(paths) <= len(cases), "the observed replay root contains more cases than its plan")
    return [exact_case(original, orig, output, path) for (orig, _), path in zip(cases, paths)]


def import_case(original, output, task, reference, sources, events):
    original_path, expected = reference
    index, seed = expected["episode_index"], expected["actual_seed"]
    for source in sources:
        prefix = f"{index:03d}_seed{seed}_*"
        for candidate in sorted((source / task / "rollouts").glob(f"{prefix}/episode.json")):
            try:
                exact_case(original, original_path, source, candidate)
            except (OSError, KeyError, TypeError, ValueError) as error:
                events.append({"task": task, "episode_index": index, "actual_seed": seed, "status": "source_rejected",
                               "source": str(candidate), "reason": str(error)})
                continue
            destination = output / task / "rollouts" / candidate.parent.name
            copy_durable_rollout(candidate.parent, destination)
            exact = exact_case(original, original_path, output, destination / "episode.json")
            events.append({"task": task, "episode_index": index, "actual_seed": seed, "status": "immutable_copy",
                           "source": str(candidate), "episode_sha256": file_digest(destination / "episode.json")})
            return exact
    return None


def replay_cursor(cases, index):
    expected = cases[index][1]
    previous_rng = cases[index - 1][1]["python_random_state_after"] if index else None
    return {"episode_index": expected["episode_index"], "requested_seed": expected["requested_seed"],
            "candidate_seed": expected["actual_seed"], "python_random_state_before": previous_rng}


def guarded_environment(ref, expected):
    class ObservedOnly(ref.TracedEnv):
        def setup_demo(self, now_ep_num, seed, **config):
            count = len(self.completed)
            if count >= self.journal.cli.episodes:
                raise ref.QuotaReached()
            if (self.task != expected["task"] or count != expected["episode_index"]
                    or self.finished_before_attempt + now_ep_num != expected["episode_index"]
                    or self.requested_seed != expected["requested_seed"] or seed != expected["actual_seed"]):
                raise OffPlanSetup(f"stopped before setup: expected actual seed {expected['actual_seed']}, received {seed}")
            return super().setup_demo(now_ep_num, seed, **config)
    return ObservedOnly


def run_one(cli, original, output, task, cases, prefix, receipt):
    index = len(prefix)
    original_path, expected = cases[index]
    cursor = replay_cursor(cases, index)
    write_report(cursor, output / task / "resume.json")
    event = {"task": task, "episode_index": index, "actual_seed": expected["actual_seed"],
             "requested_seed": expected["requested_seed"], "cursor_sha256": digest_json(cursor), "status": "started"}
    receipt["events"].append(event)
    write_report(receipt, cli.output_root / "collection_receipt.json")
    original_loader = baseline.paired.load_phase1
    original_argv, cwd = sys.argv, Path.cwd()
    try:
        install_capture(set(QUERY_INDICES), TAG)
        capture_loader = baseline.paired.load_phase1

        def load_guarded(path):
            loaded = capture_loader(path)
            loaded.TracedEnv = guarded_environment(loaded, expected)
            return loaded

        baseline.paired.load_phase1 = load_guarded
        sys.argv = [original_argv[0], "--lingbot-root", str(cli.runtime_root / "lingbot-vla"),
                    "--robotwin-root", str(cli.runtime_root / "RoboTwin"), "--output-dir", str(output),
                    "--task", task, "--max-new", "1", "--attempts", "1"]
        status = baseline.run_baseline(baseline.parse_args())
        event["returncode"] = status
        paths = paths_for(output, task)
        require(status == 0 and len(paths) == index + 1, "the official evaluator did not commit the single expected case")
        exact = exact_case(original, original_path, output, paths[index])
        event["status"] = "exact_replay"
        event["episode_sha256"] = file_digest(paths[index])
        return exact
    except (OffPlanSetup, OSError, KeyError, TypeError, ValueError, RuntimeError, SystemExit) as error:
        event["status"] = "stopped_preserve_attempt"
        event["reason"] = str(error)
        raise StopReplay(str(error)) from error
    finally:
        baseline.paired.load_phase1 = original_loader
        sys.argv = original_argv
        os.chdir(cwd)
        write_report(receipt, cli.output_root / "collection_receipt.json")


def reserve_recapture(runtime, minutes):
    marker = runtime / "failure_atlas" / MARKER
    if marker.is_file():
        try:
            pid = int(marker.read_text().strip())
            argv = (Path("/proc") / str(pid) / "cmdline").read_bytes().split(b"\0")
        except (FileNotFoundError, ProcessLookupError):
            argv = []
        require(not any(arg.rsplit(b"/", 1)[-1] == b"recapture_observed_bottle_seeds.py" for arg in argv),
                "another observed bottle recapture is active")
        marker.unlink()
    reserve_lane(runtime, time.monotonic() + minutes * 60, MARKER)


def run(cli):
    atlas = cli.runtime_root / "failure_atlas"
    original_root = cli.original_root or atlas / "runs"
    output = cli.output_root
    for protected in (atlas / "runs", original_root, *cli.prior_capture_root):
        require(not output.is_relative_to(protected) and not protected.is_relative_to(output),
                "use an output root separate from the originals and every prior capture")
    plan, cases, protocols = make_plan(original_root)
    sources = {task: source_runs(cli.prior_capture_root, task, protocols[task]) for task in BOTTLE_TASKS}
    output.mkdir(parents=True, exist_ok=True)
    ref = baseline.paired.load_phase1(HERE.parent / "phase1" / "phase1_eval.py")
    controller = atlas / "bottle_recapture_controller"
    controller.mkdir(exist_ok=True)
    with ref.run_lock(controller), ref.run_lock(output):
        plan_path = output / "replay_plan.json"
        if plan_path.is_file():
            require(read_object(plan_path) == plan, "the locked original replay plan changed")
        else:
            require(not any((output / task).exists() for task in BOTTLE_TASKS), "use a new replay root or its existing locked plan")
            write_report(plan, plan_path)
        receipt_path = output / "collection_receipt.json"
        receipt = read_object(receipt_path) if receipt_path.is_file() else {"schema": SCHEMA, "events": []}
        prefixes = {}
        new = 0
        reserved = False
        stopped = None
        try:
            for task in BOTTLE_TASKS:
                task_out = output / task
                init_task(task_out, sources[task])
                require(read_object(task_out / "run.json")["protocol"] == protocols[task]
                        and receipt_status(task_out, protocols[task]) == "matched", "the replay root no longer has its original capture receipts")
                prefix = verified_prefix(original_root / task, task_out, task, cases[task])
                prefixes[task] = prefix
                while len(prefix) < ORIGINAL_N:
                    matched = import_case(original_root / task, task_out, task, cases[task][len(prefix)], sources[task], receipt["events"])
                    if matched is None:
                        break
                    prefix.append(matched)
            for task in (() if cli.prepare_only else cli.tasks):
                task_out = output / task
                prefix = prefixes[task]
                while len(prefix) < ORIGINAL_N and (cli.max_new is None or new < cli.max_new):
                    if not reserved:
                        reserve_recapture(cli.runtime_root, cli.wait_minutes)
                        reserved = True
                    new += 1
                    prefix.append(run_one(cli, original_root / task, task_out, task, cases[task], prefix, receipt))
                    while len(prefix) < ORIGINAL_N:
                        matched = import_case(original_root / task, task_out, task, cases[task][len(prefix)], sources[task], receipt["events"])
                        if matched is None:
                            break
                        prefix.append(matched)
        except StopReplay as error:
            stopped = str(error)
        except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
            stopped = str(error)
            raise
        finally:
            receipt["plan_sha256"] = digest_json(plan)
            receipt["verified_prefix"] = {task: len(rows) for task, rows in prefixes.items()}
            receipt["complete"] = all(len(prefixes.get(task, ())) == ORIGINAL_N for task in BOTTLE_TASKS)
            receipt["stop_reason"] = stopped
            write_report(receipt, receipt_path)
        if receipt["complete"]:
            rows = [row for task in BOTTLE_TASKS for row in prefixes[task]]
            count = sum(len(row["queries"]) for row in rows)
            write_report({"schema": "lingbot-randomized-capture-audit-v1", "purpose": "observed development replay",
                          "base_sha256": baseline.paired.SOURCE_SHA, "episodes": rows,
                          "exact_queries": count, "saved_queries": count}, output / "matched_queries.json")
            if not reserved and not (atlas / MARKER).exists():
                with (atlas / MARKER).open("x", encoding="ascii") as stream:
                    stream.write(f"{os.getpid()}\n")
        print("Verified observed bottle replay prefixes", receipt["verified_prefix"], flush=True)
        if stopped:
            print(stopped, file=sys.stderr, flush=True)
            return 1
        return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-root", type=Path, required=True)
    parser.add_argument("--original-root", type=Path, help="Official runs snapshot; defaults to the runtime Atlas runs")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--prior-capture-root", type=Path, action="append", required=True)
    parser.add_argument("--task", choices=BOTTLE_TASKS, action="append", dest="tasks")
    parser.add_argument("--max-new", type=int, help="Limit fresh simulation attempts while still importing matching prefixes")
    parser.add_argument("--wait-minutes", type=int, default=15)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if (args.max_new is not None and args.max_new < 1) or args.wait_minutes < 1:
        parser.error("provide positive replay and waiting limits")
    args.runtime_root = args.runtime_root.resolve()
    args.original_root = args.original_root.resolve() if args.original_root else None
    args.output_root = args.output_root.resolve()
    args.prior_capture_root = list(dict.fromkeys(path.resolve() for path in args.prior_capture_root))
    args.tasks = args.tasks or BOTTLE_TASKS
    try:
        return run(args)
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
        parser.exit(2, f"Observed bottle recapture stopped. {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
