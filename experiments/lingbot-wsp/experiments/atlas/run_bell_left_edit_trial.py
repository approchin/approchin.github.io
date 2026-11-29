#!/usr/bin/env python3
"""Pair a left-hand Bell candidate on the two discovered failures and two same-asset successes."""

import argparse
import json
import os
from pathlib import Path
import re
import shutil

import run_bell_frozen_followup_trial as frozen
import run_bell_hover_edit_trial as bell


SCHEMA = "wsp-left-bell-four-scene-development-v1"
SELECTION_SHA = "0fd4090b002f972b213e9d1fab9cd42b61ee6d030c92dc8b21b3a4ae7d35822c"
atlas, paired, require = bell.atlas, bell.paired, bell.require


def sources(original, selection_path):
    cases, gpu, original_panel_sha = frozen.sources(original)
    require(paired.hash_file(selection_path) == SELECTION_SHA, "Unexpected left-hand discovery selection")
    selection = atlas.read_object(selection_path)
    require(selection["official_right_validation_panel_sha256"] == original_panel_sha,
            "The left-hand selection refers to a different original panel")
    targets = selection["cases"]
    controls = selection["same_asset_left_normal_q1_candidates"]
    require(len(targets) == len(controls) == 2 and len(set(controls)) == 2, "Expected two targets and two controls")
    matched, used = [], set()
    for item in targets:
        seed = item["seed"]
        require(item["task"] == frozen.TASK and item["chunk"] == 2 and item["match_archived_input"] is True
                and item["role"] == "left_bell_hover_development" and seed in cases and seed not in used,
                "Unexpected discovery target or native query")
        episode, queries, _, _, source_digest, _ = cases[seed]
        asset = episode["scene_parameters"]["{A}"]
        require(episode["official_success"] is False and episode["scene_parameters"]["{a}"] == "left" and 2 in queries,
                "Expected a scored left-arm failure that reached Q2")
        same = [s for s in controls if s in cases and cases[s][0]["official_success"] is True
                and cases[s][0]["scene_parameters"] == episode["scene_parameters"] and 1 in cases[s][1]]
        require(len(same) == 1 and same[0] not in used, "Expected one distinct original left success with identical asset")
        control = same[0]
        used.update((seed, control))
        matched.append({"asset": asset, "target": seed, "control": control,
                        "target_original_episode_sha256": source_digest,
                        "control_original_episode_sha256": cases[control][4]})
    require(len(used) == 4 and set(controls) <= used, "Incomplete same-asset left-hand panel")
    panel = {"schema": SCHEMA, "original_731_panel_sha256": original_panel_sha,
             "selection_sha256": SELECTION_SHA, "matched_pairs": matched}
    selected = {s: cases[s] for entry in matched for s in (entry["target"], entry["control"])}
    return selected, gpu, panel, atlas.digest_json(panel)


def report(args, cases, panel, panel_sha, rows):
    completed = [r for r in rows if r["status"] == "paired"]
    base = {"schema": SCHEMA, "scope": "observed left-hand development pilot", "task": frozen.TASK,
            "variant": args.variant, "candidate_sha256": args.candidate_sha256,
            "original_panel_sha256": panel_sha, "requested_seeds": list(cases), **panel}
    groups = {}
    for name, outcome in (("target", False), ("protection", True)):
        selected = [r for r in completed if r["original_success"] == outcome]
        groups[name] = {"planned": 2, "paired": len(selected),
                        "candidate_successes": sum(r["candidate_success"] for r in selected)}
    full = len(completed) == len(cases)
    atlas.write_report({**base, "complete": full, "pairs": rows}, args.output_dir/"trial_summary.json")
    seen = {r["seed"] for r in rows}
    after = sum(r["candidate_success"] for r in completed)
    summary = {**base, "complete": full, "planned": 4, "paired": len(completed), "groups": groups,
               "original_successes_paired": sum(r["original_success"] for r in completed),
               "candidate_successes_paired": after, "repaired": groups["target"]["candidate_successes"],
               "regressed": groups["protection"]["paired"]-groups["protection"]["candidate_successes"],
               "repaired_of_2": groups["target"]["candidate_successes"] if groups["target"]["paired"] == 2 else None,
               "retained_of_2": groups["protection"]["candidate_successes"] if groups["protection"]["paired"] == 2 else None,
               "scenes": rows, "pending": [s for s in cases if s not in seen],
               "unpaired": [r for r in rows if r["status"] != "paired"]}
    atlas.write_report(summary, args.output_dir/"quick_pair_summary.json")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("runtime-root", "same-device-original", "panel-file", "candidate-receipt", "output-dir"):
        parser.add_argument("--"+key, type=Path)
    parser.add_argument("--variant")
    parser.add_argument("--candidate-sha256")
    parser.add_argument("--first-seed", type=int)
    parser.add_argument("--port", type=int, default=8042)
    parser.add_argument("--lane-timeout", type=float, default=3600.)
    parser.add_argument("--server-ready-timeout", type=float, default=360.)
    parser.add_argument("--source-only", action="store_true")
    args = parser.parse_args()
    if not args.runtime_root and not (args.same_device_original and args.panel_file):
        parser.error("Provide --runtime-root or both --same-device-original and --panel-file for source verification")
    runtime = args.runtime_root.resolve() if args.runtime_root else None
    if not args.source_only and not (runtime and args.output_dir and args.candidate_receipt and args.variant
            and re.fullmatch(r"[a-z][a-z0-9_]+", args.variant) and args.variant != "original"
            and atlas.is_sha256(args.candidate_sha256) and args.candidate_sha256 != paired.SOURCE_SHA
            and 0 < args.port < 65536 and args.port != 8040 and args.lane_timeout > 0 and args.server_ready_timeout >= 0):
        parser.error("Provide the candidate identity, receipt, separate port, runtime and output")
    original = (args.same_device_original or runtime/"failure_atlas/bell_frozen_l4_followup_731").resolve()
    selection = (args.panel_file or runtime/"failure_atlas/bell_left_l4_discovery/selection.json").resolve()
    cases, gpu, panel, panel_sha = sources(original, selection)
    if args.first_seed is not None and args.first_seed not in cases:
        parser.error("--first-seed must be one of the four selected development scenes")
    if args.source_only:
        print(json.dumps({**panel, "panel_sha256": panel_sha, "verified": len(cases)}, ensure_ascii=False))
        return 0
    args.runtime_root, args.output_dir = runtime, args.output_dir.resolve()
    protected = (original/"original", original/"original_panel.json", original/"candidate", selection.parent,
                 args.candidate_receipt.resolve().parent, *(runtime/k for k in ("model","lingbot-vla","RoboTwin")))
    require(not any(args.output_dir.is_relative_to(p) or p.is_relative_to(args.output_dir) for p in protected),
            "Paired output must be separate from the original panel, selection, and models")
    require(shutil.which("ffmpeg"), "Official video encoder is unavailable")
    compiler = bell.shared.trial.verify_candidate_receipt(args.candidate_receipt.resolve(), args.candidate_sha256)
    reference = paired.load_phase1(bell.locked.WSP/"phase1/phase1_eval.py")
    identity = paired.artifact_identity(args.variant, args.candidate_sha256)
    server = {**identity, "lingbot_commit": reference.LINGBOT_REVISION, "policy_precision":"bfloat16", "gpu_uuid":gpu}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    bell.shared.check_server_process(runtime,args.variant,args.candidate_sha256,args.port)
    cwd, rows = Path.cwd(), []
    with reference.run_lock(args.output_dir), bell.shared.trial.candidate_lane({"runtime": runtime}, reference, args.lane_timeout):
        prior = args.output_dir/"trial_summary.json"
        if prior.exists():
            doc = atlas.read_object(prior)
            require((doc.get("schema"),doc.get("variant"),doc.get("candidate_sha256"),doc.get("original_panel_sha256"))
                    == (SCHEMA,args.variant,args.candidate_sha256,panel_sha), "Another trial owns this output")
        if args.server_ready_timeout:
            bell.shared.trial.wait_for_candidate(args.port,args.server_ready_timeout)
        for seed in sorted(cases, key=lambda s: s != args.first_seed):
            folder = args.output_dir/f"seed{seed}"
            try:
                bell.shared.check_server_process(runtime,args.variant,args.candidate_sha256,args.port)
                with frozen.replay_original_instruction(cases[seed]):
                    row = bell.evaluate(args,reference,cases[seed],identity,server,compiler,folder,panel_sha=panel_sha)
                row["original_panel_index"] = cases[seed][0]["episode_index"]
                row["asset"] = cases[seed][0]["scene_parameters"]["{A}"]
                atlas.write_report(row, folder/"comparison.json")
            except Exception as error:
                row = {"seed":seed, "status":"infrastructure_or_pairing_error", "error":f"{type(error).__name__}: {error}"}
            finally:
                os.chdir(cwd)
            rows.append(row)
            quick = report(args,cases,panel,panel_sha,rows)
            print(json.dumps(row, ensure_ascii=False), flush=True)
    print(json.dumps(quick, ensure_ascii=False), flush=True)
    return int(not quick["complete"])


if __name__ == "__main__":
    raise SystemExit(main())
