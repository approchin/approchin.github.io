#!/usr/bin/env python3
"""Freeze, collect and pair an independent randomized Bell validation panel for one checkpoint."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import run_bell_frozen_followup_trial as prior
import run_bell_hover_edit_trial as bell
import split_manifest as splits


TASK = "click_bell"
CANDIDATE = "3486b93bac37a735ed809cd3632202a7318a48ff54166b11d1eaae0c6a6bbd5b"
RUN_SEED = 732
SIZES = {"first": 24, "expanded": 48}
TAG = "bell_independent_validation_732"
SCHEMA = "wsp-independent-bell-validation-v1"
KNOWN_PUBLIC_WINDOWS = {0, 1, 31, 32, 33, 34, prior.RUN_SEED}
atlas, audit, paired, require = bell.atlas, bell.audit, bell.paired, bell.require


def immutable(path, value):
    try:
        splits.write_exclusive(path, value)
    except FileExistsError:
        require(atlas.read_object(path) == value, f"Immutable registration differs at {path.name}")


def registration(work):
    doc = atlas.read_object(work/"validation_contract.json")
    require(doc["schema"] == SCHEMA and doc["task"] == TASK and doc["candidate_sha256"] == CANDIDATE
            and doc["run_seed"] == RUN_SEED and doc["stage_sizes"] == SIZES and doc["split_role"] == "validation",
            "Wrong frozen validation contract")
    for key, name in (("history_sha256","observed_history.json"), ("reservation_sha256","reserved_validation_window.json")):
        require(paired.hash_file(work/name) == doc[key], f"The registered {name} changed")
    return doc, paired.hash_file(work/"validation_contract.json")


def reserve_runtime_window(runtime, digest):
    if runtime:
        path = runtime/"failure_atlas"/"validation_window_reservations"/f"{TASK}_{RUN_SEED}.json"
        immutable(path, {"schema":SCHEMA, "task":TASK, "run_seed":RUN_SEED, "candidate_sha256":CANDIDATE,
                         "validation_contract_sha256":digest})


def freeze(args, work):
    if (work/"validation_contract.json").exists():
        registered = registration(work)
        reserve_runtime_window(args.runtime_root, registered[1])
        return registered
    require(not (work/"original").exists(), "Cannot register a validation window after original scoring has started")
    roots = list(args.history_root)
    if args.runtime_root:
        atlas_root = args.runtime_root/"failure_atlas"
        for path in (atlas_root/"runs"/TASK, atlas_root/"bell_frozen_l4_followup_731"/"original"/TASK):
            if (path/"run.json").is_file():
                roots.append(path)
    require(roots or args.history_registry, "Supply the public observed runs or public split-tool history registry")
    tasks = set(atlas.official_tasks(atlas.DEFAULT_CATALOG))
    windows, keys, counts = splits.observed_registry(roots, args.history_registry, [], tasks)
    occupied = KNOWN_PUBLIC_WINDOWS | {n for t,n in windows if t == TASK}
    require(RUN_SEED not in occupied, "Public validation window already belongs to another study")
    clearance = None
    if args.window_clearance:
        claim = atlas.read_object(args.window_clearance)
        require(claim.get("task") == TASK and claim.get("run_seed") == RUN_SEED and claim.get("disjoint") is True
                and atlas.is_sha256(claim.get("prior_public_commitment_sha256")),
                "Invalid custodian declaration for this validation window")
        clearance = paired.hash_file(args.window_clearance)
    immutable(work/"observed_history.json", {"windows": sorted(occupied), "keys": sorted([list(x) for x in keys]),
              "source_counts": dict(counts), "run_roots": sorted(str(p.resolve()) for p in set(roots)),
              "public_registry_sha256": sorted(paired.hash_file(p) for p in args.history_registry)})
    immutable(work/"reserved_validation_window.json", {"schema": splits.OBSERVED, "scenes": [],
              "reserved_run_seeds": [{"task": TASK, "run_seed": RUN_SEED}]})
    doc = {"schema":SCHEMA, "split_role":"validation", "task":TASK, "candidate_sha256":CANDIDATE,
           "original_sha256":paired.SOURCE_SHA, "run_seed":RUN_SEED, "stage_sizes":SIZES,
           "registered_at_utc":splits.timestamp(), "condition":"official demo_randomized, unseen instructions",
           "inclusion":"First 24 consecutive expert-accepted originals, optionally the next 24 in the same window. Include both hands, all official outcomes, all pairing errors.",
           "expansion":"Explicit later invocation on the same frozen checkpoint; first 24, additional 24 and cumulative pairs reported separately.",
           "interpretation":{
               "first24":"Independent screening cohort. Report paired repair and retention counts overall and by arm. An arm with zero original failures supports no statement about repair.",
               "expand_for_benefit":"At least one paired repair and zero new failures in all 24 is a reason to collect the next 24.",
               "expand_for_precision":"If either arm has zero or one original failure, the same single expansion may be used to improve precision. Report any regressions. This rationale makes no claim of benefit.",
               "later_stages":"These are interpretation rules without an automatic execution gate. Larger confirmatory or final held-out panels require their own lock."},
           "history_sha256":paired.hash_file(work/"observed_history.json"),
           "reservation_sha256":paired.hash_file(work/"reserved_validation_window.json"),
           "prior_custodian_clearance_sha256":clearance,
           "final_test":"Separate custody. Supply this whole-window reservation as an observed registry when locking future splits; existing sealed allocations require disjointness confirmation by their custodian."}
    immutable(work/"validation_contract.json", doc)
    registered = registration(work)
    reserve_runtime_window(args.runtime_root, registered[1])
    return registered


def originals(work, n):
    run = work/"original"/TASK
    protocol, _, _ = atlas.run_protocol(run, set(atlas.official_tasks(atlas.DEFAULT_CATALOG)), development_seed=RUN_SEED)
    require(protocol["tasks"] == [TASK] and protocol["specialty_diagnostic"] == TAG
            and protocol["saved_query_indices"] == [0,1] and atlas.receipt_status(run,protocol) == "matched",
            "Expected the official original policy and its Q0/Q1 validation capture")
    server = atlas.read_object(run/"server-source.json")
    require(bool(server.get("gpu_uuid")) and server.get("policy_precision") == "bfloat16", "Missing original GPU/BF16 identity")
    records = sorted(audit.episodes(run,TASK).values(), key=lambda x: x[1]["episode_index"])
    require(n <= len(records) <= SIZES["expanded"], "The declared original panel has not completed or exceeds quota")
    occupied = {tuple(v) for v in atlas.read_object(work/"observed_history.json")["keys"]}
    seen = set()
    cases, ledger = {}, []
    requested = (RUN_SEED+1)*splits.WINDOW_SIZE
    condition = splits.condition_from_run(protocol)
    for i, (path, ep) in enumerate(records[:n]):
        s, side = ep["actual_seed"], ep["scene_parameters"]["{a}"]
        require(ep["task"] == TASK and ep["run_seed"] == RUN_SEED and ep["episode_index"] == i
                and ep["requested_seed"] == requested <= s and splits.window(s) == RUN_SEED
                and side in ("left","right") and type(ep["official_success"]) is bool,
                "Original sequence, setting, arm or score differs from the agreed draw")
        scene = splits.archive_scene(path.parent, TASK, condition, {TASK}, committed_only=True)
        fingerprints = set(splits.leak_keys(scene))
        require(not fingerprints.intersection(occupied | seen), "A validation scene duplicates an observed scene fingerprint")
        seen.update(fingerprints)
        requested = s+1
        queries, actions = audit.timeline(path)
        require(list(queries) == list(range(ep["policy_queries"])) and len(queries) > 0
                and list(actions) == list(range(ep["timesteps"])), "Incomplete original query or action history")
        bell.validate_noise(queries,s)
        packets = []
        for q in range(min(2,len(queries))):
            snap = path.parent/f"observations/chunk_{q:03d}.npz"
            bell.verify_commands(audit.replay.Recording(snap,ep,queries[q]),ep,queries[q],actions)
            packets.append(paired.hash_file(snap))
        sha = paired.hash_file(path)
        gate = {"task":TASK, "actual_seed":s, "setup_episode_index":i, "initial_input_sha256":queries[0]["input_sha256"],
                "first_chunk_flow_seed":queries[0]["noise"]["seed"],
                "instruction_sha256":hashlib.sha256(ep["instruction"].encode()).hexdigest()}
        measured = bell.contact(path,ep)
        cases[s] = (ep,queries,gate,{**protocol,"initial_candidate_seed":s},sha,measured)
        ledger.append({"seed":s,"index":i,"original_success":ep["official_success"],"arm":side,
                       "requested_seed":ep["requested_seed"],"source_episode_sha256":sha,
                       "trajectory_sha256":paired.hash_file(path.parent/"trajectory.jsonl"),
                       "physics_sha256":measured["physics_sha256"],"native_packet_sha256":packets})
    return cases, server["gpu_uuid"], ledger


def panel(work, stage, publish=False):
    _, contract_sha = registration(work)
    cases, gpu, ledger = originals(work, SIZES[stage])
    data = {"schema":SCHEMA, "stage":stage, "contract_sha256":contract_sha, "candidate_sha256":CANDIDATE,
            "original_run_sha256":paired.hash_file(work/"original"/TASK/"run.json"), "gpu_uuid":gpu, "cases":ledger}
    path = work/f"original_panel_{stage}.json"
    if stage == "expanded":
        first = atlas.read_object(work/"original_panel_first.json")
        require(first["contract_sha256"] == contract_sha and first["cases"] == ledger[:SIZES["first"]]
                and first["gpu_uuid"] == gpu, "The first-stage roster changed during the expansion")
    if publish:
        immutable(path,data)
    else:
        require(atlas.read_object(path) == data, "Published original panel differs from its native evidence")
    return cases, gpu, contract_sha, paired.hash_file(path)


def collect(args, work, stage):
    reserve_runtime_window(args.runtime_root, registration(work)[1])
    if stage == "expanded":
        require((work/"original_panel_first.json").is_file(), "Collect the first 24 before extending their original chain")
    folder = work/"original"/TASK
    start = len(audit.episodes(folder,TASK))
    require(start <= SIZES["expanded"], "Original collection exceeds its commitment")
    needed = max(0, SIZES[stage]-start)
    if needed:
        command = [sys.executable,"-u",str(Path(__file__).with_name("capture_specialty.py")),
                   "--diagnostic-tag",TAG,"--diagnostic-run-seed",str(RUN_SEED),
                   "--capture-chunk","0","--capture-chunk","1","--task",TASK,"--max-new",str(needed),
                   "--port",str(args.port),"--lingbot-root",str(args.runtime_root/"lingbot-vla"),
                   "--robotwin-root",str(args.runtime_root/"RoboTwin"),"--output-dir",str(folder)]
        subprocess.run(command,check=True)
    _, _, _, digest = panel(work,stage,publish=True)
    print(json.dumps({"original_panel_sha256":digest,"stage":stage,"accepted":SIZES[stage]}),flush=True)


def tally(cases, rows, selected):
    names = {(False,False):"both_fail",(False,True):"repaired",(True,False):"regressed",(True,True):"both_succeed"}
    def counts(seeds):
        cells = dict.fromkeys(names.values(),0)
        for s in seeds:
            row = rows.get(s)
            if row and row["status"] == "paired":
                cells[names[row["original_success"],row["candidate_success"]]] += 1
        complete = bool(seeds) and sum(cells.values()) == len(seeds)
        failures = sum(not cases[s][0]["official_success"] for s in seeds)
        successes = len(seeds)-failures
        return {"planned":len(seeds), "paired":sum(cells.values()), **cells,
                "retained":cells["both_succeed"], "repair_denominator_original_failures":failures,
                "retention_denominator_original_successes":successes,
                "repair_rate":cells["repaired"]/failures if complete and failures else None,
                "retention_rate":cells["both_succeed"]/successes if complete and successes else None,
                "original_success_rate":successes/len(seeds) if complete else None,
                "candidate_success_rate":(cells["repaired"]+cells["both_succeed"])/len(seeds) if complete else None,
                "delta_successes":cells["repaired"]-cells["regressed"] if complete else None,
                "exact_paired_mcnemar_p":paired.exact_mcnemar(cells) if complete and seeds else None}
    return {"all":counts(selected), **{side:counts([s for s in selected if cases[s][0]["scene_parameters"]["{a}"]==side])
                                       for side in ("left","right")}}


def trial(args, work, stage):
    cases, gpu, contract_sha, panel_sha = panel(work,stage)
    if args.source_only:
        print(json.dumps({"stage":stage,"originals_verified":len(cases),"original_panel_sha256":panel_sha}))
        return 0
    reserve_runtime_window(args.runtime_root, contract_sha)
    require(args.candidate_sha256 == CANDIDATE and args.variant != "original" and args.variant
            and re.fullmatch(r"[a-z][a-z0-9_]+",args.variant),"Only the registered bilateral checkpoint may be scored")
    require(shutil.which("ffmpeg"), "Missing official video encoder")
    output = args.output_dir.resolve()
    for source in (work/"original", args.candidate_receipt.resolve().parent, args.runtime_root/"model",
                   args.runtime_root/"lingbot-vla", args.runtime_root/"RoboTwin"):
        require(not output.is_relative_to(source) and not source.is_relative_to(output), "Validation output overlaps inputs")
    args.output_dir = output
    compiler = bell.shared.trial.verify_candidate_receipt(args.candidate_receipt.resolve(),CANDIDATE)
    reference = paired.load_phase1(bell.locked.WSP/"phase1/phase1_eval.py")
    identity = paired.artifact_identity(args.variant,CANDIDATE)
    server = {**identity,"lingbot_commit":reference.LINGBOT_REVISION,"policy_precision":"bfloat16","gpu_uuid":gpu}
    output.mkdir(parents=True,exist_ok=True)
    cwd, rows = Path.cwd(), {}
    ids = list(cases)
    with reference.run_lock(output), bell.shared.trial.candidate_lane({"runtime":args.runtime_root},reference,args.lane_timeout):
        prior_path = output/"quick_pair_summary.json"
        if prior_path.exists():
            old = atlas.read_object(prior_path)
            require((old["schema"],old["candidate_sha256"],old["contract_sha256"],old["variant"])
                    == (SCHEMA,CANDIDATE,contract_sha,args.variant) and len(old["requested_seeds"]) <= len(ids)
                    and old["requested_seeds"] == ids[:len(old["requested_seeds"])], "Incompatible validation resume")
        bell.shared.check_server_process(args.runtime_root,args.variant,CANDIDATE,args.port)
        if args.server_ready_timeout:
            bell.shared.trial.wait_for_candidate(args.port,args.server_ready_timeout)
        for seed in ids:
            folder = output/f"seed{seed}"
            try:
                bell.shared.check_server_process(args.runtime_root,args.variant,CANDIDATE,args.port)
                with prior.replay_original_instruction(cases[seed]):
                    row = bell.evaluate(args,reference,cases[seed],identity,server,compiler,folder,panel_sha=contract_sha)
                row.update(arm=cases[seed][0]["scene_parameters"]["{a}"],original_panel_index=cases[seed][0]["episode_index"])
                atlas.write_report(row,folder/"comparison.json")
            except Exception as exc:
                row = {"seed":seed,"status":"infrastructure_or_pairing_error","error":f"{type(exc).__name__}: {exc}"}
            finally:
                os.chdir(cwd)
            rows[seed] = row
            out = {"schema":SCHEMA,"split_role":"validation","stage":stage,"task":TASK,"variant":args.variant,
                   "candidate_sha256":CANDIDATE,"contract_sha256":contract_sha,"original_panel_sha256":panel_sha,
                   "requested_seeds":ids,"complete":len(rows)==len(cases) and all(r["status"]=="paired" for r in rows.values()),
                   "cumulative":tally(cases,rows,ids), "first24":tally(cases,rows,ids[:SIZES["first"]]),
                   "additional24":tally(cases,rows,ids[SIZES["first"]:]) if stage=="expanded" else None,
                   "scenes":list(rows.values()),"unpaired":[r for r in rows.values() if r["status"]!="paired"],
                   "pending":[s for s in ids if s not in rows]}
            atlas.write_report(out,prior_path)
            print(json.dumps({"seed":seed,"status":row["status"],"paired":out["cumulative"]["all"]["paired"]}),flush=True)
    if out["complete"]:
        immutable(output/f"completed_{stage}.json",out)
    return int(not out["complete"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    op = p.add_mutually_exclusive_group()
    for name in ("freeze","collect-original","source-only"):
        op.add_argument("--"+name,action="store_true")
    p.add_argument("--same-device-original",type=Path,required=True,help="Dedicated independent validation root")
    p.add_argument("--runtime-root",type=Path)
    p.add_argument("--history-root",action="append",type=Path,default=[],help="Additional public observed run directory")
    p.add_argument("--history-registry",action="append",type=Path,default=[],help="Additional public observed-registry JSON")
    p.add_argument("--window-clearance",type=Path,help="Optional public prior-custodian disjointness attestation")
    p.add_argument("--stage",choices=SIZES,default="first")
    p.add_argument("--panel-file",type=Path,help="Existing original_panel_first.json or original_panel_expanded.json")
    p.add_argument("--candidate-sha256")
    p.add_argument("--candidate-receipt",type=Path)
    p.add_argument("--variant")
    p.add_argument("--output-dir",type=Path)
    p.add_argument("--port",type=int)
    p.add_argument("--server-ready-timeout",type=float,default=360.)
    p.add_argument("--lane-timeout",type=float,default=3600.)
    args = p.parse_args()
    work = args.same_device_original.resolve()
    args.runtime_root = args.runtime_root.resolve() if args.runtime_root else None
    if args.candidate_sha256 is not None and args.candidate_sha256 != CANDIDATE:
        p.error("The registered checkpoint SHA must match exactly")
    if args.panel_file:
        possible = {(work/f"original_panel_{s}.json"):s for s in SIZES}
        if args.panel_file.resolve() not in possible:
            p.error("--panel-file must be this study's registered first or expanded roster")
        args.stage = possible[args.panel_file.resolve()]
    if args.port is None:
        args.port = 8040 if args.collect_original else 8042
    if not 0 < args.port < 65536 or not args.lane_timeout > 0 or not args.server_ready_timeout >= 0:
        p.error("Invalid deployment port or timeout")
    if args.freeze or args.collect_original:
        if args.collect_original and not args.runtime_root:
            p.error("Original collection requires --runtime-root")
        work.mkdir(parents=True,exist_ok=True)
        with (work/".collection.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if args.freeze:
                _, digest = freeze(args,work)
                print(json.dumps({"validation_contract_sha256":digest,"registered_sizes":SIZES,"candidate_sha256":CANDIDATE}))
            else:
                collect(args,work,args.stage)
        return 0
    if not args.source_only and not (args.runtime_root and args.output_dir and args.candidate_receipt and args.variant
                                     and args.candidate_sha256 == CANDIDATE and args.port != 8040):
        p.error("Scoring requires the candidate service, original run, receipt, and output directory")
    return trial(args,work,args.stage)


if __name__ == "__main__":
    raise SystemExit(main())
