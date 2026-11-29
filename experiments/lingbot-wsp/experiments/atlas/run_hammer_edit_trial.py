#!/usr/bin/env python3
"""Retest a hammer candidate with the official Randomized scene and success rule."""

import argparse
import json
from pathlib import Path
import re
import sys

import run_baseline as baseline


def mark_specialty_candidate(variant, checksum):
    release_identity = baseline.paired.artifact_identity
    release_loader = baseline.paired.load_phase1

    def artifact_identity(_variant, _checksum):
        return release_identity(variant, checksum)

    def load_phase1(path):
        reference = release_loader(path)
        release_protocol = reference.run_protocol

        def run_protocol(args):
            return {**release_protocol(args), "checkpoint": variant,
                    "checkpoint_revision_expected_on_server": f"sha256:{checksum}",
                    "specialty_diagnostic": "hammer original-scene closed-loop trial",
                    "specialty_trial_runner_sha256": baseline.paired.hash_file(Path(__file__))}

        reference.run_protocol = run_protocol
        return reference

    baseline.paired.artifact_identity = artifact_identity
    baseline.paired.load_phase1 = load_phase1


def episode(run, seed=None):
    paths = sorted((run / "beat_block_hammer/rollouts").glob("*/episode.json"))
    if seed is not None:
        paths = [path for path in paths if json.loads(path.read_text())["actual_seed"] == seed]
    path, = paths
    row = json.loads(path.read_text())
    with (path.parent / "trajectory.jsonl").open(encoding="utf-8") as events:
        queries = {item["chunk_index"]: item for line in events if (item := json.loads(line))["event"] == "paired_query"}
    return row, queries, json.loads((path.parent / "atlas.json").read_text())


def compare(reference, candidate, destination):
    original, original_queries, original_diagnosis = episode(reference, seed=3200000)
    edited, edited_queries, edited_diagnosis = episode(candidate)
    common = sorted(original_queries.keys() & edited_queries.keys())
    fields = ("task", "actual_seed", "setting", "instruction_type", "instruction", "scene_parameters")
    exact = (bool(common) and common[0] == 0 and all(original[k] == edited[k] for k in fields)
             and original_queries[0]["input_sha256"] == edited_queries[0]["input_sha256"]
             and all(original_queries[i]["noise"] == edited_queries[i]["noise"] for i in common))
    table = {"scope": "one-scene development closed-loop retest", "matched_exactly": exact,
             "shared_noise_queries": common,
             "reference": {key: original[key] for key in ("official_success", "timesteps", "actual_seed")},
             "candidate": {key: edited[key] for key in ("official_success", "timesteps", "actual_seed")},
             "reference_physics": original_diagnosis["telemetry"]["summary"],
             "candidate_physics": edited_diagnosis["telemetry"]["summary"]}
    temporary = destination.with_suffix(".part")
    temporary.write_text(json.dumps(table, indent=2, allow_nan=False) + "\n")
    temporary.replace(destination)
    print(json.dumps({k: table[k] for k in ("matched_exactly", "reference", "candidate")}), flush=True)
    return int(not exact)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--candidate-sha256", required=True)
    parser.add_argument("--reference-run", type=Path, required=True)
    parser.add_argument("--comparison", type=Path, required=True)
    if any(flag in sys.argv[1:] for flag in ("--help", "-h")):
        parser.print_help()
        baseline.parse_args()
    options, remaining = parser.parse_known_args()
    if options.variant == "original" or not re.fullmatch(r"[a-z][a-z0-9_]+", options.variant):
        parser.error("Choose a distinct development candidate name")
    if not re.fullmatch(r"[0-9a-f]{64}", options.candidate_sha256) or options.candidate_sha256 == baseline.paired.SOURCE_SHA:
        parser.error("Use the verified candidate digest")
    sys.argv[1:] = remaining
    cli = baseline.parse_args()
    if cli.task != "beat_block_hammer" or cli.max_new != 1 or cli.output_dir.parent.name == "runs":
        raise ValueError("Use a separate output directory for the one-scene hammer trial")
    mark_specialty_candidate(options.variant, options.candidate_sha256)
    code = baseline.run_baseline(cli)
    raise SystemExit(code or compare(options.reference_run.resolve(), cli.output_dir, options.comparison.resolve()))
