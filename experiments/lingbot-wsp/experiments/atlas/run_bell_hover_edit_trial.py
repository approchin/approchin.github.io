#!/usr/bin/env python3
"""Score a static candidate on four frozen official L4 click_bell scenes."""

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import capture_original_query_prefix as prefix
from measure_alarmclock import alarm_contacts
import run_alarmclock_edit_trial as shared


TASK = "click_bell"
PANEL = ((3200007, 2, False), (3200016, 2, False), (3200012, 1, True), (3200017, 1, True))
PANEL_SHA = "2a8551bc9d95b2ccbf1240d79798e4b96b2455e0b9cb2a1db1ef01cefabb5b71"
SCHEMA = "wsp-bell-hover-l4-weight-trial-v1"
atlas, audit, paired, locked = shared.atlas, shared.audit, shared.paired, shared.locked
require = atlas.require


def contact(episode_path, ep):
    meta = atlas.read_object(episode_path.parent / "atlas.json")
    raw = episode_path.parent / "physics.jsonl.gz"
    require(all(meta[k] == ep[k] for k in atlas.EPISODE_IDENTITY) and meta["telemetry"]["status"] == "complete"
            and paired.hash_file(raw) == meta["telemetry"]["sha256"], "Incomplete or mismatched bell telemetry")
    with gzip.open(raw, "rt", encoding="utf-8") as data:
        first = json.loads(next(data))
        require(first["event"] == "initial", "Missing initial physical state")
        initial = first["state"]
        ref = initial["task_reference"]
        side = ref["closed_command_side"]
        require(ref["actor"] == "bell" and ref["contact_point_id"] == 0
                and side in ("left", "right") and side == ep["scene_parameters"]["{a}"],
                "Wrong physical bell or gripper reference")
        body = initial["actors"]["bell"]["body"]
        hand = initial["grippers"][side]
        labels = set(hand["driven_contact_bodies"] + hand["fixed_contact_bodies"])
        reset = bool(alarm_contacts(initial["state"], body, labels))
        center = np.asarray(ref["center_world_m"])
        touch, xyz, steps = None, None, 0
        for line in data:
            row = json.loads(line)
            if row["event"] != "executed_action":
                continue
            state = row["state"]
            require(row["timestep"] == steps == state["action_index"] and not state.get("missing"),
                    "Unverified bell physical action index")
            if touch is None and alarm_contacts(state, body, labels):
                touch = steps
                xyz = (1000*(np.asarray(state["tcp_world"][side][:3]) - center)).tolist()
            steps += 1
    require(steps == ep["timesteps"], "Incomplete bell physical trace")
    return {"initial_fingertip_contact": reset, "first_fingertip_contact_action": touch,
            "first_contact_wrist_minus_bell_xyz_mm": xyz, "physics_sha256": meta["telemetry"]["sha256"]}


def validate_noise(queries, seed):
    for q, item in queries.items():
        noise = item["noise"]
        require(item["timestep"] == 50*q and noise["seed"] == paired.derived_seed("flow", TASK, seed, q)
                and noise["shape"] == [1, 50, 75] and noise["dtype"] == "torch.bfloat16"
                and atlas.is_sha256(noise["sha256"]), "Unexpected BF16 flow-noise provenance")


def verify_commands(record, episode, query, actions):
    request, returned, _ = audit.replay.load_observation(record, np)
    start = query["timestep"]
    issued = [actions[t] for t in range(start, min(start+50, episode["timesteps"]))]
    require(audit.matches_commands(issued, returned) and request["task"] == episode["instruction"],
            "The captured request or executed original command bytes differ")


def sources(original, early):
    late, _, gpu = prefix.read_prefix_recordings(original)
    q0, _, early_gpu = prefix.read_prefix_recordings(early)
    require(gpu == early_gpu and set(late) == {(TASK,s,q) for s,q,_ in PANEL}
            and set(q0) == {(TASK,s,0) for s,_,_ in PANEL}, "Expected the four fixed L4 bell pairs")
    cases, fingerprints = {}, []
    for seed, chunk, success in PANEL:
        packet, early_packet = late[TASK,seed,chunk], q0[TASK,seed,0]
        folder = packet.path.parent
        receipt_path, early_receipt_path = folder/"receipt.json", early_packet.path.parent/"receipt.json"
        rec, zero = atlas.read_object(receipt_path), atlas.read_object(early_receipt_path)
        root = folder/"prefix"
        protocol = atlas.read_object(root/"run.json")["protocol"]
        require(atlas.receipt_status(root, protocol) == "matched", "Original L4 checkpoint identity differs")
        original_server = atlas.read_object(root/"server-source.json")
        ep_path, ep = audit.episodes(root, TASK)[seed]
        sha = paired.hash_file(ep_path)
        require(rec["scored_on_capture_runtime"] is True and rec["episode"] == ep == zero["episode"]
                and zero["source_episode_sha256"] == sha and zero["matching_archived_queries"] == [0]
                and zero["scored_on_capture_runtime"] is False and ep["official_success"] is success
                and ep["run_seed"] == 31 and ep["scene_parameters"]["{a}"] == "right"
                and rec["original_server"] == original_server and original_server["gpu_uuid"] == gpu
                and original_server["gpu_name"] == "NVIDIA L4", "Original episode or Q0 provenance differs")
        queries, actions = audit.timeline(ep_path)
        require(list(queries) == list(range(ep["policy_queries"])) and list(actions) == list(range(ep["timesteps"])),
                "Incomplete original action/query history")
        validate_noise(queries, seed)
        for selected, snap in ((0,early_packet), (chunk,packet)):
            source_query = queries[selected]
            require(all(source_query[k] == snap.query[k] for k in ("chunk_index","timestep","noise","input_sha256")),
                    "Scored episode and native packet describe different observations")
            verify_commands(snap, ep, source_query, actions)
        gate_path = ep_path.parent/"first-query-gate.json"
        gate = atlas.read_object(gate_path)
        require(gate["actual_seed"] == seed and gate["task"] == TASK and gate["variant"] == "original"
                and gate["model_sha256"] == paired.SOURCE_SHA and gate["initial_input_sha256"] == queries[0]["input_sha256"]
                and gate["first_chunk_flow_seed"] == queries[0]["noise"]["seed"]
                and gate["instruction_sha256"] == hashlib.sha256(ep["instruction"].encode()).hexdigest(),
                "Original scene gate differs")
        measured = contact(ep_path, ep)
        hashes = [seed,sha,paired.hash_file(ep_path.parent/"trajectory.jsonl"),paired.hash_file(gate_path),
                  measured["physics_sha256"],paired.hash_file(receipt_path),paired.hash_file(packet.path),
                  paired.hash_file(early_receipt_path),paired.hash_file(early_packet.path)]
        fingerprints.append(hashes)
        cases[seed] = (ep, queries, gate, protocol, sha, measured)
    require(atlas.digest_json(fingerprints) == PANEL_SHA, "Original L4 four-scene panel fingerprint differs")
    return cases, gpu


def evaluate(args, reference, case, identity, server, compiler, folder, *, panel_sha=PANEL_SHA):
    ep, originals, original_gate, protocol, original_sha, original_touch = case
    seed = ep["actual_seed"]
    cli = SimpleNamespace(lingbot_root=args.runtime_root/"lingbot-vla", robotwin_root=args.runtime_root/"RoboTwin",
                          tasks=[TASK], seed=ep["run_seed"], episodes=100, setting=ep["setting"],
                          instruction_type=ep["instruction_type"], checkpoint_revision=reference.CHECKPOINT_REVISION,
                          port=args.port, host="127.0.0.1", connect_timeout=120, inference_timeout=180,
                          output_dir=folder/"candidate")
    live = reference.run_protocol(cli)
    require(all(protocol.get(k) == v for k,v in live.items() if k != "initial_candidate_seed")
            and protocol["initial_candidate_seed"] == seed, "Official bell replay protocol differs")
    cli.episodes = 1
    cli.output_dir.mkdir(parents=True, exist_ok=True)
    current = {**live, "arm": identity, "checkpoint": args.variant,
               "checkpoint_revision_expected_on_server": "sha256:"+args.candidate_sha256,
               "episodes_per_task": 1, "initial_candidate_seed": seed, "evaluation_purpose": "observed_weight_trial",
               "specialty_diagnostic": SCHEMA, "original_panel_sha256": panel_sha, "source_original_episode_sha256": original_sha,
               "candidate_compiler": compiler, "trial_runner_sha256": paired.hash_file(Path(__file__).resolve())}
    journal = reference.Journal(cli, current)
    gate = {**original_gate, "schema": SCHEMA, "variant": args.variant, "model_sha256": args.candidate_sha256,
            "source_episode_sha256": original_sha}
    if not journal.records[TASK]:
        evaluator, client = reference.load_evaluator(cli)
        with patch.object(paired, "query_hook", shared.capture_first_two(paired.query_hook, originals)):
            locked.evaluate_one(reference, evaluator, client, cli, journal, gate, server)
    locked.audit_commit(reference, journal, gate, server)
    candidate, = journal.records[TASK]
    require(all(candidate[k] == ep[k] for k in ("actual_seed","setting","instruction","instruction_type","scene_parameters",
                                                 "step_limit","initial_head_rgb_sha256")), "Paired scene fingerprint differs")
    path = (journal.root/candidate["trajectory"]).parent/"episode.json"
    queries, actions = audit.timeline(path)
    require(list(queries) == list(range(candidate["policy_queries"]))
            and list(actions) == list(range(candidate["timesteps"])), "Incomplete candidate action/query history")
    validate_noise(queries, seed)
    common = range(min(len(originals), len(queries)))
    require(len(common) > 0 and all(queries[i]["noise"] == originals[i]["noise"] for i in common),
            "BF16 initial noise differs on a shared query")
    for q in range(min(2, len(queries))):
        snap = path.parent/f"observations/chunk_{q:03d}.npz"
        verify_commands(audit.replay.Recording(snap, candidate, queries[q]), candidate, queries[q], actions)
    measured = contact(path, candidate)
    return {"seed": seed, "status": "paired", "original_success": ep["official_success"],
            "candidate_success": candidate["official_success"], "original_steps": ep["timesteps"], "candidate_steps": candidate["timesteps"],
            "source_episode_sha256": original_sha, "candidate_episode_sha256": paired.hash_file(path),
            "matched_common_noise_queries": len(common), "identical_input_query_indices": [
                i for i in common if queries[i]["input_sha256"] == originals[i]["input_sha256"]],
            "setup_episode_index": gate["setup_episode_index"], "original_contact": original_touch, "candidate_contact": measured,
            "original_first_fingertip_contact_action": original_touch["first_fingertip_contact_action"],
            "candidate_first_fingertip_contact_action": measured["first_fingertip_contact_action"]}


def reports(args, rows):
    completed = {r["seed"]:r for r in rows if r["status"] == "paired"}
    base = {"schema": SCHEMA, "task": TASK, "variant": args.variant, "candidate_sha256": args.candidate_sha256,
            "original_panel_sha256": PANEL_SHA, "requested_seeds": [s for s,_,_ in PANEL]}
    atlas.write_report({**base, "pairs": rows}, args.output_dir/"trial_summary.json")
    groups = {}
    for name, expected in (("target",False),("protection",True)):
        seen = [completed[s] for s,_,was in PANEL if expected == was and s in completed]
        groups[name] = {"planned": 2, "paired": len(seen), "candidate_successes": sum(r["candidate_success"] for r in seen)}
    quick = {**base, "complete": len(completed) == 4, "groups": groups, "scenes": rows,
             "repaired_of_2": groups["target"]["candidate_successes"] if groups["target"]["paired"] == 2 else None,
             "retained_of_2": groups["protection"]["candidate_successes"] if groups["protection"]["paired"] == 2 else None,
             "unpaired": [r for r in rows if r["status"] != "paired"],
             "pending": [s for s,_,_ in PANEL if not any(r["seed"] == s for r in rows)]}
    atlas.write_report(quick, args.output_dir/"quick_pair_summary.json")
    return quick


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("runtime-root","same-device-original","early-controls","candidate-receipt","output-dir"):
        parser.add_argument("--"+name, type=Path)
    parser.add_argument("--variant")
    parser.add_argument("--candidate-sha256")
    parser.add_argument("--first-seed", type=int, choices=[s for s,_,_ in PANEL])
    parser.add_argument("--port", type=int, default=8042)
    parser.add_argument("--lane-timeout", type=float, default=3600.)
    parser.add_argument("--server-ready-timeout", type=float, default=360.)
    parser.add_argument("--source-only", action="store_true")
    args = parser.parse_args()
    if not (args.runtime_root or args.same_device_original):
        parser.error("Specify --runtime-root or --same-device-original")
    if args.runtime_root:
        args.runtime_root = args.runtime_root.resolve()
    original = (args.same_device_original or args.runtime_root/"failure_atlas/bell_hover_l4_original").resolve()
    bundled = original/"early_protection"
    early = (args.early_controls or (bundled if bundled.is_dir() else original.parent/"bell_hover_l4_early_controls")).resolve()
    cases, gpu = sources(original, early)
    if args.source_only:
        print(json.dumps({"task": TASK, "panel_sha256": PANEL_SHA, "verified_originals": {
            s:{"official_success":c[0]["official_success"], "first_fingertip_contact_action":c[-1]["first_fingertip_contact_action"]}
            for s,c in cases.items()}}, sort_keys=True))
        return 0
    if not (args.runtime_root and args.output_dir and args.candidate_receipt and args.variant and
            re.fullmatch(r"[a-z][a-z0-9_]+", args.variant) and args.variant != "original" and
            atlas.is_sha256(args.candidate_sha256) and args.candidate_sha256 != paired.SOURCE_SHA and
            0 < args.port < 65536 and args.port != 8040 and args.lane_timeout > 0 and args.server_ready_timeout >= 0):
        parser.error("Specify a separate candidate port, identity, receipt and output directory")
    args.output_dir = args.output_dir.resolve()
    for protected in (original,early,args.candidate_receipt.resolve().parent,
                      *(args.runtime_root/v for v in ("model","lingbot-vla","RoboTwin"))):
        require(not (args.output_dir.is_relative_to(protected) or protected.is_relative_to(args.output_dir)),
                "Candidate output overlaps protected inputs")
    require(shutil.which("ffmpeg"), "Official video encoder is unavailable")
    compiler = shared.trial.verify_candidate_receipt(args.candidate_receipt.resolve(), args.candidate_sha256)
    reference = paired.load_phase1(locked.WSP/"phase1/phase1_eval.py")
    identity = paired.artifact_identity(args.variant, args.candidate_sha256)
    server = {**identity, "lingbot_commit": reference.LINGBOT_REVISION, "policy_precision": "bfloat16", "gpu_uuid": gpu}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    shared.check_server_process(args.runtime_root,args.variant,args.candidate_sha256,args.port)
    cwd, rows = Path.cwd(), []
    with reference.run_lock(args.output_dir), shared.trial.candidate_lane({"runtime":args.runtime_root},reference,args.lane_timeout):
        prior = args.output_dir/"trial_summary.json"
        if prior.is_file():
            old = atlas.read_object(prior)
            require((old.get("schema"), old.get("variant"), old.get("candidate_sha256"), old.get("original_panel_sha256"))
                    == (SCHEMA, args.variant, args.candidate_sha256, PANEL_SHA), "Another trial owns this output")
        if args.server_ready_timeout:
            shared.trial.wait_for_candidate(args.port, args.server_ready_timeout)
        for seed,_,_ in sorted(PANEL, key=lambda item: item[0] != args.first_seed):
            folder = args.output_dir/f"seed{seed}"
            try:
                shared.check_server_process(args.runtime_root,args.variant,args.candidate_sha256,args.port)
                row = evaluate(args,reference,cases[seed],identity,server,compiler,folder)
                atlas.write_report(row,folder/"comparison.json")
            except Exception as error:
                row = {"seed":seed,"status":"infrastructure_or_pairing_error","error":f"{type(error).__name__}: {error}"}
            finally:
                os.chdir(cwd)
            rows.append(row)
            quick = reports(args,rows)
            print(json.dumps(row, ensure_ascii=False), flush=True)
    print(json.dumps(quick, ensure_ascii=False), flush=True)
    return int(not quick["complete"])


if __name__ == "__main__":
    raise SystemExit(main())
