#!/usr/bin/env python3
"""Verify exact policy inputs and issued actions in original development replays."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase2"))
import replay_probe as replay
from paired_eval import derived_seed

from summarize import DEFAULT_CATALOG, episode_rows, integer, is_sha256, official_tasks, read_object, receipt_status
from summarize import require, run_protocol, write_report


CAPTURE_FIELDS = {"specialty_diagnostic", "saved_query_indices", "specialty_capture_sha256"}
EPISODE_FIELDS = ("task", "episode_index", "actual_seed", "setting", "instruction_type", "instruction",
                  "scene_parameters", "step_limit", "timesteps", "official_success")


def episodes(root, task):
    result = {}
    for path in sorted((root / task / "rollouts").glob("*/episode.json")):
        item = read_object(path)
        seed = item["actual_seed"]
        if item["task"] != task or seed in result:
            raise ValueError(f"Unexpected or repeated committed episode in {path}")
        result[seed] = path, item
    return result


def timeline(episode_path):
    queries, actions = {}, {}
    with (episode_path.parent / "trajectory.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            item = json.loads(line)
            if item["event"] == "paired_query":
                chunk = item["chunk_index"]
                if chunk in queries or item["timestep"] != chunk * replay.ACTION_STEPS:
                    raise ValueError(f"Invalid query sequence in {episode_path}")
                queries[chunk] = item
            if item["event"] == "executed_action":
                timestep = item["timestep"]
                if timestep in actions or timestep // replay.ACTION_STEPS != item["chunk_index"]:
                    raise ValueError(f"Invalid action sequence in {episode_path}")
                actions[timestep] = item["action"]
    return queries, actions


def matches_commands(rows, commands):
    if not rows or any(row is None for row in rows):
        return False
    observed = np.asarray(rows, dtype=np.float32)
    expected = commands[:len(rows)]
    return observed.shape == expected.shape and observed.tobytes() == expected.tobytes()


def audit(original_root, capture_root, tasks):
    evidence = {"schema": "lingbot-randomized-capture-audit-v1", "purpose": "observed development replay",
                "base_sha256": replay.SOURCE_SHA, "episodes": []}
    verified = {}
    for task in tasks:
        original_run = original_root / task
        captured_run = capture_root / task
        reference = read_object(original_run / "run.json")["protocol"]
        captured = read_object(captured_run / "run.json")["protocol"]
        if ({k: v for k, v in captured.items() if k not in CAPTURE_FIELDS} != reference
                or reference["arm"]["model_sha256"] != replay.SOURCE_SHA
                or reference["arm"]["variant"] != "original" or reference["task_setting"] != "demo_randomized"
                or not captured["specialty_diagnostic"]):
            raise ValueError(f"The {task} capture does not match the original Randomized protocol")
        initial = episodes(original_run, task)
        recorded = episodes(captured_run, task)
        if not recorded:
            raise ValueError(f"No committed development replay for {task}")
        for seed, (path, item) in recorded.items():
            row = {"task": task, "actual_seed": seed, "official_success": item["official_success"], "queries": []}
            evidence["episodes"].append(row)
            if seed not in initial:
                row["episode_metadata_matched"] = False
                row["reason"] = "reference seed absent"
                continue
            original_path, original = initial[seed]
            metadata_equal = all(original[key] == item[key] for key in EPISODE_FIELDS)
            row["episode_metadata_matched"] = metadata_equal
            original_queries, original_actions = timeline(original_path)
            captured_queries, captured_actions = timeline(path)
            for chunk in sorted(captured["saved_query_indices"]):
                if chunk not in captured_queries:
                    continue
                observed = captured_queries[chunk]
                query = original_queries.get(chunk)
                snapshot = path.parent / f"observations/chunk_{chunk:03d}.npz"
                record = replay.Recording(snapshot, item, observed)
                _, commands, _ = replay.load_observation(record, np)
                first = observed["timestep"]
                count = min(replay.ACTION_STEPS, item["timesteps"] - first)
                before = [original_actions.get(step) for step in range(first, first + count)]
                after = [captured_actions.get(step) for step in range(first, first + count)]
                matched_input = query is not None and all(query[k] == observed[k] for k in ("input_sha256", "noise"))
                matched_commands = matches_commands(before, commands) and matches_commands(after, commands)
                exact = metadata_equal and matched_input and matched_commands
                row["queries"].append({"chunk_index": chunk, "timestep": first,
                    "input_and_noise_matched": matched_input, "executed_commands_matched": matched_commands,
                    "executed_commands": count, "exact": exact, "input_sha256": observed["input_sha256"],
                    "noise_sha256": observed["noise"]["sha256"], "snapshot_sha256": replay.hash_file(snapshot)})
                if exact:
                    verified[(task, seed, chunk)] = record
    evidence["exact_queries"] = len(verified)
    evidence["saved_queries"] = sum(len(row["queries"]) for row in evidence["episodes"])
    return evidence, verified


def audit_development(capture_root, tasks, run_seed):
    """Verify original-model captures from a distinct development seed block."""
    evidence = {"schema": "lingbot-randomized-development-capture-v1", "purpose": "development capture",
                "base_sha256": replay.SOURCE_SHA, "run_seed": run_seed, "episodes": []}
    verified = {}
    official = set(official_tasks(DEFAULT_CATALOG))
    capture_sha = replay.hash_file(Path(__file__).with_name("capture_specialty.py"))
    for task in tasks:
        root = capture_root / task
        protocol, _, _ = run_protocol(root, official, development_seed=run_seed)
        indices = protocol["saved_query_indices"]
        require(protocol["tasks"] == [task] and protocol["specialty_capture_sha256"] == capture_sha,
                f"Unexpected original capture provenance for {task}")
        require(isinstance(indices, list) and indices and all(integer(i, 0, 199) for i in indices)
                and len(set(indices)) == len(indices), f"Invalid captured query indices for {task}")
        problems = []
        audited, _ = episode_rows(root, protocol, receipt_status(root, protocol), problems, quick=False)
        require(audited and not problems, f"Invalid or missing committed development chain for {task}: {problems[:3]}")
        for entry in audited:
            path = Path(entry["episode"])
            require(not entry["evidence_gaps"], f"Incomplete development evidence for {path}: {entry['evidence_gaps']}")
            item = read_object(path)
            seed = item["actual_seed"]
            queries, actions = timeline(path)
            require(set(queries) == set(range(item["policy_queries"])) and set(actions) == set(range(item["timesteps"])),
                    f"Incomplete query or action sequence in {path}")
            row = {"task": task, "actual_seed": seed, "official_success": item["official_success"],
                   "episode_sha256": replay.hash_file(path), "queries": []}
            evidence["episodes"].append(row)
            for chunk in sorted(set(indices) & queries.keys()):
                query = queries[chunk]
                noise = query["noise"]
                require(noise["seed"] == derived_seed("flow", task, seed, chunk) and is_sha256(noise["sha256"])
                        and noise["shape"] == [1, replay.ACTION_STEPS, 75] and noise["dtype"] == "torch.bfloat16",
                        f"Invalid deterministic noise record in {path}, chunk {chunk}")
                snapshot = path.parent / f"observations/chunk_{chunk:03d}.npz"
                record = replay.Recording(snapshot, item, query)
                _, commands, _ = replay.load_observation(record, np)
                first = query["timestep"]
                end = min(first + replay.ACTION_STEPS, item["timesteps"])
                nominal = [actions[step] for step in range(first, end)]
                require(matches_commands(nominal, commands), f"Saved actions differ from the original trace for {snapshot}")
                row["queries"].append({"chunk_index": chunk, "timestep": first, "executed_commands": len(nominal),
                                       "input_sha256": query["input_sha256"], "noise_sha256": noise["sha256"],
                                       "snapshot_sha256": replay.hash_file(snapshot)})
                verified[(task, seed, chunk)] = record
    evidence["verified_queries"] = len(verified)
    return evidence, verified


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--original", type=Path)
    mode.add_argument("--development-run-seed", type=int)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--task", action="append", required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if len(set(args.task)) != len(args.task) or any(not name.replace("_", "").isalnum() for name in args.task):
        parser.error("Provide distinct RoboTwin task names")
    if args.output and args.output.exists():
        parser.error("Use a new audit output path")
    if args.original is not None:
        evidence, _ = audit(args.original, args.capture, args.task)
    else:
        evidence, _ = audit_development(args.capture, args.task, args.development_run_seed)
    write_report(evidence, args.output)
