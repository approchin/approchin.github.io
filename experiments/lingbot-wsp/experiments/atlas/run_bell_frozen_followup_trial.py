#!/usr/bin/env python3
"""Pair the frozen Bell candidate with all twelve original randomized run-731 episodes."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
from unittest.mock import patch

from collect_bell_frozen_followup import EPISODES, FROZEN_SHA, RUN_SEED, TASK
import run_bell_hover_edit_trial as bell


SCHEMA = "wsp-frozen-bell-followup-weight-trial-v1"
atlas, audit, paired = bell.atlas, bell.audit, bell.paired
require = atlas.require


def sources(root):
    panel_path = root / "original_panel.json"
    ledger = atlas.read_object(panel_path)
    rows = ledger["cases"]
    require(ledger["schema"] == "wsp-frozen-bell-followup-original-v1" and ledger["task"] == TASK
            and ledger["candidate_sha256"] == FROZEN_SHA and ledger["run_seed"] == RUN_SEED
            and len(rows) == EPISODES and [r["index"] for r in rows] == list(range(EPISODES)),
            "Expected the complete ordered twelve-scene frozen Bell panel")
    run = root / "original" / TASK
    protocol, _, _ = atlas.run_protocol(run, set(atlas.official_tasks(atlas.DEFAULT_CATALOG)), development_seed=RUN_SEED)
    require(protocol["tasks"] == [TASK] and protocol["specialty_diagnostic"] == "bell_unit_frozen_731"
            and atlas.receipt_status(run, protocol) == "matched", "Original panel protocol or server differs")
    server = atlas.read_object(run / "server-source.json")
    require(server["gpu_name"] == "NVIDIA L4" and server["gpu_uuid"], "Expected the original L4 policy service")
    records = audit.episodes(run, TASK)
    require(len(records) == EPISODES and set(records) == {r["seed"] for r in rows},
            "The ledger must include every committed original episode")
    start = (RUN_SEED+1)*100_000
    requested = start
    cases = {}
    for row in rows:
        seed = row["seed"]
        path, ep = records[seed]
        source_sha = paired.hash_file(path)
        require(type(seed) is int and type(row["index"]) is int and type(row["original_success"]) is bool
                and source_sha == row["source_episode_sha256"] and ep["episode_index"] == row["index"]
                and ep["official_success"] is row["original_success"] and ep["run_seed"] == RUN_SEED
                and start <= requested == ep["requested_seed"] <= seed < start+100_000
                and ep["setting"] == "demo_randomized" and ep["instruction_type"] == "unseen",
                "Original seed sequence, scene identity or official outcome differs")
        requested = seed + 1
        queries, actions = audit.timeline(path)
        require(list(queries) == list(range(ep["policy_queries"])) and list(actions) == list(range(ep["timesteps"]))
                and len(queries) > 0, "Incomplete original trace")
        bell.validate_noise(queries, seed)
        for index in range(min(2, len(queries))):
            snapshot = path.parent / f"observations/chunk_{index:03d}.npz"
            record = audit.replay.Recording(snapshot, ep, queries[index])
            bell.verify_commands(record, ep, queries[index], actions)
        gate = {"task": TASK, "actual_seed": seed, "setup_episode_index": ep["episode_index"],
                "initial_input_sha256": queries[0]["input_sha256"], "first_chunk_flow_seed": queries[0]["noise"]["seed"],
                "instruction_sha256": hashlib.sha256(ep["instruction"].encode()).hexdigest()}
        # The frozen archive owns a whole official seed block. This locked replay starts at its one accepted seed.
        replay_protocol = {**protocol, "initial_candidate_seed": seed}
        cases[seed] = (ep, queries, gate, replay_protocol, source_sha, bell.contact(path, ep))
    return cases, server["gpu_uuid"], paired.hash_file(panel_path)


def reports(args, cases, panel_sha, rows):
    completed = [r for r in rows if r["status"] == "paired"]
    requested = list(cases)
    outcomes = {(False, False): "both_fail", (False, True): "repaired",
                (True, False): "regressed", (True, True): "both_succeed"}
    counts = dict.fromkeys(outcomes.values(), 0)
    for row in completed:
        counts[outcomes[row["original_success"], row["candidate_success"]]] += 1
    base = {"schema": SCHEMA, "task": TASK, "variant": args.variant, "candidate_sha256": FROZEN_SHA,
            "run_seed": RUN_SEED, "original_panel_sha256": panel_sha, "requested_seeds": requested}
    full = len(completed) == EPISODES
    atlas.write_report({**base, "complete": full, "pairs": rows}, args.output_dir / "trial_summary.json")
    groups = {}
    for label, success in (("target",False), ("protection",True)):
        selected = [row for row in completed if row["original_success"] == success]
        groups[label] = {"planned": sum(c[0]["official_success"] == success for c in cases.values()),
                         "paired": len(selected), "candidate_successes": sum(row["candidate_success"] for row in selected)}
    seen = {r["seed"] for r in rows}
    summary = {**base, "planned": EPISODES, "paired": len(completed), "complete": full, "groups": groups,
               "original_successes_in_frozen_panel": groups["protection"]["planned"],
               "original_successes_paired": counts["regressed"] + counts["both_succeed"],
               "candidate_successes_paired": counts["repaired"] + counts["both_succeed"],
               "paired_counts": counts, "repaired": counts["repaired"], "regressed": counts["regressed"],
               "delta_successes": counts["repaired"]-counts["regressed"] if full else None,
               "scenes": rows, "unpaired": [r for r in rows if r["status"] != "paired"],
               "pending": [s for s in requested if s not in seen]}
    atlas.write_report(summary, args.output_dir / "quick_pair_summary.json")
    return summary


def replay_original_instruction(case):
    """Keep the official simulator's draw, but match the archived policy input."""
    episode, _, gate, _, source_sha, _ = case
    text = episode["instruction"]
    digest = hashlib.sha256(text.encode()).hexdigest()
    require(digest == gate["instruction_sha256"], "Frozen original instruction digest differs")
    factory = bell.locked.locked_env_class

    def bound_env(reference, expected):
        base = factory(reference, expected)

        class OriginalTextReplayEnv(base):
            def set_instruction(self, instruction):
                require(self.seed == episode["actual_seed"] and self.expert_info == episode["scene_parameters"],
                        "The frozen instruction can only be replayed in its original scene")
                if instruction != text:
                    self.event("replayed_original_instruction", source_episode_sha256=source_sha,
                               generated_instruction_sha256=hashlib.sha256(instruction.encode()).hexdigest(),
                               replayed_instruction_sha256=digest)
                return super().set_instruction(text)

        return OriginalTextReplayEnv

    return patch.object(bell.locked, "locked_env_class", bound_env)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runtime-root", type=Path)
    p.add_argument("--same-device-original", type=Path, required=True, help="Collector output containing original_panel.json")
    p.add_argument("--panel-file", type=Path, help="Optional explicit path to that same original_panel.json")
    p.add_argument("--variant")
    p.add_argument("--candidate-sha256")
    p.add_argument("--candidate-receipt", type=Path)
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--port", type=int, default=8042)
    p.add_argument("--first-seed", type=int)
    p.add_argument("--lane-timeout", type=float, default=3600.)
    p.add_argument("--server-ready-timeout", type=float, default=360.)
    p.add_argument("--source-only", action="store_true")
    args = p.parse_args()
    root = args.same_device_original.resolve()
    if args.panel_file and args.panel_file.resolve() != root/"original_panel.json":
        p.error("--panel-file must identify the collector's original_panel.json")
    if args.candidate_sha256 is not None and args.candidate_sha256 != FROZEN_SHA:
        p.error("This follow-up accepts only the previously frozen Bell candidate SHA")
    if not args.source_only and not (
            args.runtime_root and args.output_dir and args.candidate_receipt and args.candidate_sha256 == FROZEN_SHA
            and args.variant and args.variant != "original" and re.fullmatch(r"[a-z][a-z0-9_]+", args.variant)
            and 0 < args.port < 65536 and args.port != 8040 and args.lane_timeout > 0 and args.server_ready_timeout >= 0):
        p.error("Provide the frozen candidate, its receipt, runtime, separate port and output directory")
    cases, gpu, panel_sha = sources(root)
    if args.first_seed is not None and args.first_seed not in cases:
        p.error("--first-seed must belong to the committed twelve-scene panel")
    if args.source_only:
        print(json.dumps({"verified": len(cases), "run_seed": RUN_SEED, "candidate_sha256": FROZEN_SHA,
                          "panel_sha256":panel_sha,"ordered_seeds":list(cases)}))
        return 0
    args.runtime_root, args.output_dir = args.runtime_root.resolve(), args.output_dir.resolve()
    for source in (root/"original", root/"original_panel.json", args.candidate_receipt.resolve().parent,
                   *(args.runtime_root/k for k in ("model","lingbot-vla","RoboTwin"))):
        require(not (args.output_dir.is_relative_to(source) or source.is_relative_to(args.output_dir)),
                "Candidate output overlaps protected inputs")
    require(shutil.which("ffmpeg"), "Official video encoder is unavailable")
    compiler = bell.shared.trial.verify_candidate_receipt(args.candidate_receipt.resolve(), FROZEN_SHA)
    reference = paired.load_phase1(bell.locked.WSP/"phase1/phase1_eval.py")
    identity = paired.artifact_identity(args.variant, FROZEN_SHA)
    server = {**identity, "lingbot_commit":reference.LINGBOT_REVISION,"policy_precision":"bfloat16","gpu_uuid":gpu}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    bell.shared.check_server_process(args.runtime_root,args.variant,FROZEN_SHA,args.port)
    cwd, rows = Path.cwd(), []
    with reference.run_lock(args.output_dir), bell.shared.trial.candidate_lane({"runtime": args.runtime_root}, reference, args.lane_timeout):
        prior = args.output_dir/"trial_summary.json"
        if prior.is_file():
            prev = atlas.read_object(prior)
            require((prev.get("schema"),prev.get("variant"),prev.get("candidate_sha256"),prev.get("original_panel_sha256"))
                    == (SCHEMA,args.variant,FROZEN_SHA,panel_sha), "Another trial owns this output")
        if args.server_ready_timeout:
            bell.shared.trial.wait_for_candidate(args.port,args.server_ready_timeout)
        for seed in sorted(cases, key=lambda s: s != args.first_seed):
            folder = args.output_dir/f"seed{seed}"
            try:
                bell.shared.check_server_process(args.runtime_root,args.variant,FROZEN_SHA,args.port)
                with replay_original_instruction(cases[seed]):
                    row = bell.evaluate(args,reference,cases[seed],identity,server,compiler,folder,panel_sha=panel_sha)
                row["original_panel_index"] = cases[seed][0]["episode_index"]
                atlas.write_report(row, folder/"comparison.json")
            except Exception as error:
                row = {"seed":seed, "status":"infrastructure_or_pairing_error","error":f"{type(error).__name__}: {error}"}
            finally:
                os.chdir(cwd)
            rows.append(row)
            quick = reports(args,cases,panel_sha,rows)
            print(json.dumps(row,ensure_ascii=False),flush=True)
    print(json.dumps(quick,ensure_ascii=False),flush=True)
    return int(not quick["complete"])


if __name__ == "__main__":
    raise SystemExit(main())
