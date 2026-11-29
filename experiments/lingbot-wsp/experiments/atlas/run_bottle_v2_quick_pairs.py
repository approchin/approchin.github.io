#!/usr/bin/env python3
"""Run the existing closed-loop bottle evaluator on the fixed 3+3 Development panel.

Use the same flags as run_bottle_edit_trial.py, excluding --seeds. A dedicated
candidate policy server must already be running. --summarize-only reads an
existing trial directory and does not start a simulator or contact a server.
"""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from summarize import is_sha256, read_object, require, write_report


PANEL = ((3500017, False), (3200009, True), (3500002, False),
         (3200008, True), (3500009, False), (3500007, True))
SEEDS = [seed for seed, _ in PANEL]


def check_identity(trial, variant, candidate_sha):
    require(trial.get("schema") == "wsp-observed-bottle-weight-trial-v1" and trial.get("variant") == variant
            and trial.get("candidate_sha256") == candidate_sha and trial.get("requested_seeds") == SEEDS,
            "trial identity or ordered panel differs; use the matching candidate output directory")


def summarize(root, variant, candidate_sha):
    path = root / "trial_summary.json"
    entries = []
    if path.is_file():
        trial = read_object(path)
        check_identity(trial, variant, candidate_sha)
        entries = trial["pairs"]
    require([r["seed"] for r in entries] == SEEDS[:len(entries)] and len(entries) <= len(SEEDS),
            "unexpected trial result order or repeated seed")
    groups = {name: {"planned": 3, "paired": 0, "candidate_successes": 0,
                     "candidate_failures": 0, "unpaired": 0, "pending": 0} for name in ("target", "protection")}
    scenes = []
    for i, (seed, original_success) in enumerate(PANEL):
        group = "protection" if original_success else "target"
        stats = groups[group]
        if i >= len(entries) or entries[i]["status"] != "paired":
            status = "pending" if i >= len(entries) else "unpaired"
            stats[status] += 1
            scenes.append({"seed": seed, "group": group, "status": status, "official_outcome_counted": False})
            continue
        row = entries[i]
        pair = read_object(root / f"seed{seed}" / "comparison.json")
        require(pair["schema"] == "wsp-observed-bottle-closed-loop-pair-v1" and pair["actual_seed"] == seed
                and pair["candidate_sha256"] == candidate_sha and pair["same_initial_model_input"] is True
                and 0 in pair["identical_input_query_indices"] and pair["matched_common_noise_queries"] > 0
                and pair["original"]["official_success"] is original_success and row["original_success"] is original_success
                and type(row["candidate_success"]) is bool and pair["candidate"]["official_success"] is row["candidate_success"],
                f"invalid paired receipt for {seed}")
        stats["paired"] += 1
        stats["candidate_successes" if row["candidate_success"] else "candidate_failures"] += 1
        scenes.append({"seed": seed, "group": group, "status": "paired",
                       "original_success": original_success, "candidate_success": row["candidate_success"]})
    repaired = groups["target"]["candidate_successes"]
    retained = groups["protection"]["candidate_successes"]
    complete = all(stats["paired"] == stats["planned"] for stats in groups.values())
    return {"schema": "wsp-bottle-quick-pairs-v2", "variant": variant, "candidate_sha256": candidate_sha,
            "reference": "archived original Development rollouts", "required_pairs": len(PANEL), "complete": complete,
            "repaired_of_3": repaired if groups["target"]["paired"] == 3 else None,
            "retained_of_3": retained if groups["protection"]["paired"] == 3 else None,
            "headline": f"修复 {repaired}/3，保持 {retained}/3" if complete else "配对尚未全部完成",
            "groups": groups, "scenes": scenes}


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--candidate-sha256", required=True)
    parser.add_argument("--summarize-only", action="store_true")
    args, extra = parser.parse_known_args()
    require(args.variant != "original" and is_sha256(args.candidate_sha256), "supply a distinct candidate identity")
    require(not any(x.startswith("--seed") for x in extra), "this pilot has a frozen six-scene panel")
    root = args.output_dir.resolve()
    original_report = root / "trial_summary.json"
    if original_report.exists():
        check_identity(read_object(original_report), args.variant, args.candidate_sha256)
    rc = 0
    if not args.summarize_only:
        # The child retains its normal process identity and registered simulation lane.
        runner = Path(__file__).with_name("run_bottle_edit_trial.py")
        rc = subprocess.run([sys.executable, "-B", str(runner), *extra, "--variant", args.variant,
                             "--candidate-sha256", args.candidate_sha256, "--output-dir", str(root),
                             "--seeds", *map(str, SEEDS)], check=False).returncode
    result = summarize(root, args.variant, args.candidate_sha256)
    if root.is_dir():
        write_report(result, root / "quick_pair_summary.json")
    print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)
    return rc if rc else int(not result["complete"])


if __name__ == "__main__":
    raise SystemExit(main())
