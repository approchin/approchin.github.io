#!/usr/bin/env python3
"""Run and audit the frozen Bell primary and control assignments on a new locked panel."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import run_locked_scene as runner
import split_manifest as core
import summarize_locked_pairs as stats


TASK = "click_bell"
N, M = 150, 40
PRIMARY = ("original", "proposed")
CONTROL_NAMES = ("reverse_readout", "random_13", "random_29", "random_47", "left_only", "right_only")
PUBLIC_WINDOWS = (0, 1, 31, 32, 33, 34, 731, 732)
SCHEMA = "wsp-bell-final-subsample-v1"
SUBSET = tuple(((2 * i + 1) * N) // (2 * M) for i in range(M))
ANALYSIS = Path(__file__).resolve().parents[1] / "recipes" / "bell_analysis.json"
require = core.require


def load_study(args):
    private, public = core.read_locked(args.private, args.public)
    lock = core.read_candidate_lock(core.candidate_lock_path(args.private), public)
    require(core.digest_json(lock) == args.expect_candidate_lock
            and core.file_digest(ANALYSIS) == lock["analysis_plan_sha256"],
            "Study arms and analysis differ from the independent lock")
    arms = lock["arms"]
    design = core.read_object(ANALYSIS)["bell_final"]
    require(arms == design["arms"] and design["control_ordinals"] == list(SUBSET),
            "The frozen model arms or control assignments differ")
    official = set(core.official_tasks(core.DEFAULT_CATALOG))
    observed = core.observed_registry(args.observed_root, args.observed_registry, args.prior_private, official)
    require(all((TASK, seed) in observed[0] for seed in PUBLIC_WINDOWS)
            and core.digest_json([sorted(observed[0]), sorted(observed[1])]) == private["exclusion_index_sha256"],
            "The lock requires the same exposure inventory and the public development/validation exclusions")
    core.audit_splits(private["splits"], observed)
    roster = sorted(private["splits"]["held_out"]["scenes"], key=core.exact_key)
    require(all(scene["task"] == TASK and scene["condition"]["setting"] == "demo_randomized"
                and scene["condition"]["instruction_type"] == "unseen" for scene in roster),
            "Use official Randomized Bell scenes with unseen instructions")
    return private, public, arms, observed, roster, schedule(roster, arms), None


def schedule(roster, arms):
    receipts = [r["expert_receipt_sha256"] for r in roster]
    require(len(receipts)==N and len(set(receipts))==N and all(core.is_sha256(x) for x in receipts),
            "Expected 150 distinct locked precheck receipts")
    return {arm:tuple(receipts[i] for i in (range(N) if arm in PRIMARY else SUBSET)) for arm in arms}


def check_coverage(assignment, rows):
    expected = {(a,r) for a,receipts in assignment.items() for r in receipts}
    require(len(rows)==len(expected) and set(rows)==expected,
            "An unregistered, repeated, extra or missing arm/receipt pair was found")


def receipt_index(plan_path,roster):
    plan = core.read_object(plan_path)
    names = plan["splits"]["held_out"]["accepted_scene_receipts"]
    idx = {}
    for name in names:
        path = (plan_path.parent/name).resolve(strict=True)
        digest = core.file_digest(path)
        require(digest not in idx,"Repeated expert receipt")
        idx[digest] = path
    require(set(idx) == {s["expert_receipt_sha256"] for s in roster},"Receipt files differ from the external roster lock")
    return idx


def arm_window(matrix, bounds):
    """Use global ascending roster ordinals for a scheduling window."""
    if bounds is None:
        return matrix
    start, stop = bounds
    primary = matrix["original"]
    require(0 <= start < stop <= len(primary), "Invalid sealed roster window")
    allowed = set(primary[start:stop])
    return {arm: tuple(receipt for receipt in assigned if receipt in allowed)
            for arm, assigned in matrix.items()}


def run_one_arm(args, study):
    _, _, arms, _, _, matrix, _ = study
    require(args.arm in arms,"Unregistered arm")
    source = receipt_index(args.plan,study[4])
    bounds = getattr(args, "roster_window", None)
    selected = arm_window(matrix, bounds)[args.arm]
    # The official child re-verifies its individual receipt, candidate lock, server identity,
    # camera/state/instruction, and seeded BF16 response. It never advances to another scene.
    failed = 0
    for receipt in selected:
        cmd = [sys.executable,"-B",str(Path(runner.__file__).resolve()),"--private",str(args.private),"--public",str(args.public),
               "--expect-candidate-lock",args.expect_candidate_lock,"--split","held_out","--arm",args.arm,
               "--scene-receipt",str(source[receipt]),"--output-root",str(args.result_root),
               "--lingbot-root",str(args.lingbot_root),"--robotwin-root",str(args.robotwin_root),"--port",str(args.port)]
        if args.texture_receipt:
            cmd.extend(("--texture-receipt",str(args.texture_receipt)))
        done = subprocess.run(cmd,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        failed += done.returncode != 0
    return {"arm":args.arm,"complete":failed==0,"infrastructure_or_pairing_pending":failed,
            "committed_or_previously_verified":len(selected)-failed}


def audit_slot(root, name, model, scene, receipt_path, study, lock_id):
    _,public,_,_,_,_,_ = study
    receipt = core.read_object(receipt_path)
    receipt_sha = scene["expert_receipt_sha256"]
    directory = root/name/receipt_sha
    protocol = core.read_object(directory/"run.json")["protocol"]
    arm = protocol["arm"]
    server = core.read_object(directory/"server-source.json")
    commits = list(directory.glob("*/rollouts/*/episode.json"))
    require(len(commits)==1 and protocol["locked_scene_schema"]==core.LOCKED_RESULT and protocol["split"]=="held_out"
            and protocol["tasks"]==[TASK] and protocol["study_commitment_sha256"]==public["commitment_sha256"]
            and protocol["candidate_lock_sha256"]==lock_id and protocol["expert_receipt_sha256"]==receipt_sha
            and core.file_digest(receipt_path)==receipt_sha and receipt["expert_accepted"] is True
            and receipt["policy_calls"]==receipt["policy_actions"]==0 and receipt["protocol_sha256"]==core.digest_json(receipt["protocol"])
            and protocol["precheck_protocol_sha256"]==receipt["protocol_sha256"]
            and protocol["setup_episode_index"]==receipt["protocol"]["setup_episode_index"]
            and protocol["initial_candidate_seed"]==scene["actual_seed"] and protocol["run_seed"]==core.window(scene["actual_seed"])
            and protocol["policy_action_chunk_size"]==core.CHUNK_SIZE and arm["variant"]==server["variant"]==name
            and arm["model_sha256"]==server["model_sha256"]==model and arm["pair_protocol"]==core.PAIR_PROTOCOL
            and server.get("policy_precision")=="bfloat16" and server.get("gpu_uuid"),"Invalid archived slot or service identity")
    actual = core.archive_scene(commits[0].parent,TASK,core.condition_from_run(protocol),{TASK},committed_only=True)
    require(core.exact_key(actual)==core.exact_key(scene) and actual["requested_seed"]==actual["actual_seed"]
            and all(actual["fingerprints"].get(k)==v for k,v in scene["fingerprints"].items()),
            "Archived slot differs from its exact frozen case")
    episode, queries = core.trajectory_queries(directory,commits[0],actual)
    core.audit_first_query(commits[0],episode,protocol,arm,scene,queries)
    require(queries[0]["input_sha256"]==receipt["initial_input_sha256"]
            and queries[0]["noise"]["seed"]==receipt["first_chunk_flow_seed"]
            and core.digest_json(queries[0]["input_sha256"])==scene["fingerprints"]["initial_observation_sha256"]
            and hashlib.sha256(episode["instruction"].encode()).hexdigest()==receipt["instruction_sha256"]
            and type(episode["official_success"]) is bool and episode["scene_parameters"]["{a}"] in ("left","right"),
            "Archived first request, original official text or outcome differs")
    outcome = stats.audited_outcomes({name:{receipt_sha:(directory,commits[0],episode)}})[name][receipt_sha]
    return {**outcome,"side":episode["scene_parameters"]["{a}"],"gpu":server["gpu_uuid"],
            "parameter_sha256":core.digest_json(episode["scene_parameters"]),
            "instruction":receipt["instruction_sha256"],"noise":[q["noise"]["sha256"] for q in queries]}


def effect(before, after, *, infer=False):
    pairs = list(zip(before,after,strict=True))
    if not pairs:
        return {"pairs":0,"paired_counts":dict.fromkeys(stats.OUTCOMES.values(),0),
                "repair_among_original_failures":stats.proportion(0,0),"retention":stats.proportion(0,0)}
    result=stats.effect_summary(pairs,infer=infer,targets=("no_sampled_finger_contact_with_press_object",))
    cells=result["paired_counts"]
    result["retention"]=stats.proportion(cells["both_succeed"],cells["both_succeed"]+cells["regressed"])
    return result


def verify(args,study,root):
    private,_,arms,observed,roster,matrix,_ = study
    sources = receipt_index(args.plan,roster)
    # Native verifier's complete rectangle remains the primary analysis.
    primary = core.verify_results([root/a for a in PRIMARY],private,{a:arms[a] for a in PRIMARY},"held_out",
                                  set(core.official_tasks(core.DEFAULT_CATALOG)),candidate_lock_sha256=args.expect_candidate_lock,observed=observed)
    check_coverage(matrix,[p.parent.relative_to(root).parts for p in root.rglob("run.json")])
    check_coverage(matrix,[p.parents[3].relative_to(root).parts for p in root.rglob("episode.json")])
    by_sha = {s["expert_receipt_sha256"]:s for s in roster}
    rows = {a:{r:audit_slot(root,a,sha,by_sha[r],sources[r],study,args.expect_candidate_lock)
               for r in matrix[a]} for a,sha in arms.items()}
    result = {}
    for a in arms:
        if a=="original":
            continue
        subset = matrix[a]
        bases, candidates = [rows["original"][r] for r in subset], [rows[a][r] for r in subset]
        require(all(all(x[k]==y[k] for k in ("gpu","instruction","side","parameter_sha256"))
                    for x,y in zip(bases,candidates,strict=True)),"Device, scene, arm or exact official prompt differs within a pair")
        result[a] = {"vs_original":effect(bases,candidates,infer=a=="proposed"),"by_active_arm":{}}
        for side in ("left","right"):
            ix = [i for i,x in enumerate(bases) if x["side"]==side]
            result[a]["by_active_arm"][side] = effect([bases[i] for i in ix],[candidates[i] for i in ix])
        if a!="proposed":
            result[a]["vs_proposed_on_same_subset"] = effect([rows["proposed"][r] for r in subset],candidates)
    # Compare longer shared prefixes too, including queries after original termination if multiple controls continue.
    common = [roster[i]["expert_receipt_sha256"] for i in SUBSET]
    noise = core.compare_noise_prefixes({a:{r:rows[a][r]["noise"] for r in common} for a in arms},common)
    return {"verified":True,"primary_audit":primary,"secondary_bf16_audit":noise,"effects":result}


def preview(controls=CONTROL_NAMES):
    return {"primary_pairs":N,"prespecified_control_pairs_each":M,"control_count":len(controls),
            "zero_based_control_ordinals":SUBSET,"maximum_rollouts":2*N+len(controls)*M,
            "custody":"Local owner-only permissions do not isolate users of the same OS account. Use an independent evaluator account for blind custody."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("preview", "run-arm", "verify"))
    for name in ("private", "public", "plan", "result-root", "lingbot-root", "robotwin-root", "texture-receipt", "output"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--expect-candidate-lock")
    parser.add_argument("--arm", choices=(*PRIMARY, *CONTROL_NAMES))
    parser.add_argument("--port", type=int, default=8040)
    parser.add_argument("--roster-window", metavar=("START", "STOP"), type=int, nargs=2)
    core.add_observed_options(parser)
    args = parser.parse_args()

    if args.command == "preview":
        report = preview()
    else:
        for name in ("private", "public", "plan", "result_root"):
            if getattr(args, name) is None:
                parser.error("Supply --private, --public, --plan, --result-root and --expect-candidate-lock")
        if not core.is_sha256(args.expect_candidate_lock):
            parser.error("Supply the independently recorded candidate lock SHA-256")
        study = load_study(args)
        if args.command == "run-arm":
            if not (args.arm and args.lingbot_root and args.robotwin_root and 1 <= args.port <= 65535):
                parser.error("For run-arm provide the arm, both official source roots, and a valid policy port")
            report = run_one_arm(args, study)
        else:
            report = verify(args, study, args.result_root / study[1]["study_id"] / "held_out")
    if args.output:
        core.write_exclusive(args.output, report)
    else:
        print(json.dumps(report, indent=2, allow_nan=False))
    return int(report.get("complete") is False)


if __name__ == "__main__":
    raise SystemExit(main())
