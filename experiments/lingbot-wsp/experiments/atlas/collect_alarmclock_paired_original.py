#!/usr/bin/env python3
"""Collect fresh official original rollouts on the GPU used by the edit trial."""

import argparse
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np

import run_alarmclock_edit_trial as trial


def read_references(output, archived_protocol, archived_cases, panel, archived_panel_sha):
    """Use each original rollout's verified command and observation bytes."""
    summary = trial.atlas.read_object(output / "same_device_original_summary.json")
    rows = {row["seed"]: row for row in summary["scenes"]}
    trial.atlas.require(summary["complete"] and summary["archived_panel_sha256"] == archived_panel_sha
                        and set(rows) == {seed for seed, _ in panel}, "A full same-device original panel is required")
    cases, records, fingerprints, evidence_rows = {}, {}, [], []
    gpu_uuids = set()
    for seed, _ in panel:
        root = output / f"seed{seed}" / "candidate"
        identity = trial.atlas.read_object(root / "server-source.json")
        trial.atlas.require(trial.atlas.receipt_status(root, archived_protocol) == "matched"
                            and identity.get("gpu_uuid"), "Original rollout identity differs")
        gpu_uuids.add(identity["gpu_uuid"])
        row = rows[seed]
        path, episode = trial.audit.episodes(root, trial.TASK)[seed]
        episode_sha = trial.paired.hash_file(path)
        trial.atlas.require(row["status"] == "paired" and row["candidate_episode_sha256"] == episode_sha
                            and row["source_episode_sha256"] == archived_cases[seed][2][0]
                            and episode["official_success"] is row["candidate_success"], "Mismatched original rollout receipt")
        queries, actions = trial.audit.timeline(path)
        receipt = trial.atlas.read_object(path.parent / "first-query-gate.json")
        trial.atlas.require(queries[0]["input_sha256"] == receipt["initial_input_sha256"]
                            and list(queries) == list(range(episode["policy_queries"]))
                            and list(actions) == list(range(episode["timesteps"])), "Original rollout trace is incomplete")
        hashes = [episode_sha, trial.paired.hash_file(path.parent / "trajectory.jsonl")]
        seen_queries = []
        for q in (0, 1):
            capture = path.parent / f"observations/chunk_{q:03d}.npz"
            query = queries[q]
            noise = query["noise"]
            trial.atlas.require(noise["seed"] == trial.paired.derived_seed("flow", trial.TASK, seed, q)
                                and trial.atlas.is_sha256(noise["sha256"]) and noise["shape"] == [1, 50, 75]
                                and noise["dtype"] == "torch.bfloat16", "Original query noise provenance differs")
            recording = trial.audit.replay.Recording(capture, episode, query)
            _, commands, _ = trial.audit.replay.load_observation(recording, np)
            start = query["timestep"]
            actual = [actions[t] for t in range(start, min(start + 50, len(actions)))]
            trial.atlas.require(trial.audit.matches_commands(actual, commands), "Original snapshot and issued commands differ")
            capture_sha = trial.paired.hash_file(capture)
            hashes.append(capture_sha)
            seen_queries.append({"chunk_index": q, "timestep": start, "executed_commands": len(actual),
                                 "input_sha256": query["input_sha256"], "noise_sha256": query["noise"]["sha256"],
                                 "snapshot_sha256": capture_sha})
            records[trial.TASK, seed, q] = recording
        cases[seed] = (episode, queries, hashes)
        fingerprints.append([seed, *hashes])
        evidence_rows.append({"task": trial.TASK, "actual_seed": seed, "official_success": episode["official_success"],
                              "episode_sha256": episode_sha, "queries": seen_queries})
    trial.atlas.require(len(gpu_uuids) == 1, "Same-device originals came from different GPUs")
    gpu_uuid, = gpu_uuids
    evidence = {"schema": "wsp-same-device-original-alarmclock-development-v1", "purpose": "development capture",
                "base_sha256": trial.paired.SOURCE_SHA, "run_seed": 32, "gpu_uuid": gpu_uuid,
                "episodes": evidence_rows, "verified_queries": len(records),
                "source_archive_panel_sha256": archived_panel_sha}
    return cases, trial.atlas.digest_json(fingerprints), evidence, records


def replay_inputs(output, historical_development):
    protocol, archived = trial.sources(historical_development)
    _, _, evidence, records = read_references(output, protocol, archived, trial.PANEL, trial.PANEL_SHA)
    return evidence, records


def collect(runtime, development, output, panel_file, port):
    panel, source_sha = trial.load_panel(panel_file)
    original_protocol, cases = trial.sources(development, panel, source_sha)
    reference = trial.paired.load_phase1(trial.locked.WSP / "phase1/phase1_eval.py")
    digest = trial.paired.SOURCE_SHA
    identity = trial.paired.artifact_identity("original", digest)
    server = {**identity, "lingbot_commit": reference.LINGBOT_REVISION, "policy_precision": "bfloat16"}
    args = SimpleNamespace(runtime_root=runtime, port=port, variant="original", candidate_sha256=digest,
                           panel_sha=source_sha)
    existing_cwd = Path.cwd()
    output.mkdir(parents=True, exist_ok=True)
    results = []
    with reference.run_lock(output):
        # Recheck the interrupted normal and the repaired case first for this Development panel.
        seeds = [seed for seed, _ in panel]
        if panel_file is None:
            seeds = [3300032, 3300014, *[seed for seed in seeds if seed not in (3300032, 3300014)]]
        for seed in seeds:
            directory = output / f"seed{seed}"
            record = directory / "comparison.json"
            try:
                row = trial.evaluate(args, reference, original_protocol, cases[seed], identity, server, None, directory,
                                     record_original_input=True)
                trial.atlas.write_report(row, record)
            except Exception as error:
                row = {"seed": seed, "status": "infrastructure_or_pairing_error",
                       "error": f"{type(error).__name__}: {error}"}
            finally:
                os.chdir(existing_cwd)
            results.append(row)
            trial.atlas.write_report({"task": trial.TASK, "complete": len(results) == len(seeds)
                                     and all(item["status"] == "paired" for item in results),
                                     "archived_panel_sha256": source_sha, "scenes": results},
                                    output / "same_device_original_summary.json")
            print(json.dumps(row), flush=True)
    return int(any(row["status"] != "paired" for row in results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-root", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--development-root", type=Path)
    mode.add_argument("--prefix-plan", type=Path, help="Capture specific original queries without scoring the prefixes")
    mode.add_argument("--bell-frozen-followup", type=Path, help="Collect the frozen Bell follow-up with the shared original service")
    mode.add_argument("--bell-independent-validation", action="store_true", help="Collect a preregistered Bell validation stage")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--panel-file", type=Path)
    parser.add_argument("--validation-stage", choices=("first", "expanded"), default="first")
    parser.add_argument("--port", type=int, default=8040)
    parser.add_argument("--reserve-lane", action="store_true", help="Share the verified original service with the Atlas")
    args = parser.parse_args()
    runtime = args.runtime_root.resolve()
    marker = runtime / "failure_atlas/alarmclock_original_development.pid"
    try:
        if args.reserve_lane:
            from capture_bottle_phase_replays import reserve_lane

            reserve_lane(runtime, time.monotonic() + 1800, marker.name)
        if args.bell_independent_validation:
            from run_bell_independent_validation import collect as bell_validation

            bell_validation(args, args.output.resolve(), args.validation_stage)
            raise SystemExit(0)
        if args.bell_frozen_followup is not None:
            from collect_bell_frozen_followup import collect as bell_followup

            raise SystemExit(bell_followup(runtime, args.bell_frozen_followup.resolve(), args.output.resolve(), args.port))
        if args.prefix_plan is not None:
            from capture_original_query_prefix import collect as capture_prefixes

            raise SystemExit(capture_prefixes(runtime, args.prefix_plan.resolve(), args.output.resolve(), args.port))
        raise SystemExit(collect(runtime, args.development_root.resolve(), args.output.resolve(),
                                 args.panel_file, args.port))
    finally:
        if args.reserve_lane and marker.is_file() and marker.read_text().strip() == str(os.getpid()):
            marker.unlink()
