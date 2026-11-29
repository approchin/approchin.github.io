#!/usr/bin/env python3
"""Pair a candidate with six known original Randomized alarm-clock Development rollouts."""

import argparse
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import audit_capture as audit
import run_bottle_edit_trial as trial
import run_locked_scene as locked
import summarize as atlas


TASK = "click_alarmclock"
PANEL = ((3300028, False), (3300001, True), (3300014, False),
         (3300013, True), (3300037, False), (3300032, True))
# Canonical SHA over ordered [seed, episode, trajectory, original Q0 NPZ, original Q1 NPZ].
PANEL_SHA = "cf47225aeeb871c097d35d18473374ece1ce07ecb89b113ce9db50cd019d3cd3"
SCHEMA = "wsp-alarmclock-development-weight-trial-v1"
paired = locked.paired


def load_panel(path):
    if path is None:
        return PANEL, PANEL_SHA
    manifest = atlas.read_object(path)
    atlas.require(manifest.get("task") == TASK and atlas.is_sha256(manifest.get("original_panel_sha256")),
                  "invalid Development panel manifest")
    panel = tuple((item["seed"], item["original_success"]) for item in manifest["cases"])
    atlas.require(len(panel) == 6 and len({seed for seed, _ in panel}) == 6
                  and all(type(seed) is int and type(success) is bool for seed, success in panel)
                  and sum(success for _, success in panel) == 3, "expected three failures and three protections")
    return panel, manifest["original_panel_sha256"]


def sources(directory, panel=PANEL, panel_sha=PANEL_SHA):
    root = directory / TASK
    protocol, _, _ = atlas.run_protocol(root, set(atlas.official_tasks(atlas.DEFAULT_CATALOG)), development_seed=32)
    atlas.require(protocol["tasks"] == [TASK] and atlas.receipt_status(root, protocol) == "matched",
                  "original Development protocol or server receipt differs")
    records = audit.episodes(root, TASK)
    cases, fingerprints = {}, []
    for seed, success in panel:
        path, ep = records[seed]
        atlas.require(ep["run_seed"] == 32 and ep["official_success"] is success
                      and ep["scene_parameters"]["{a}"] == "left", "frozen original scene differs")
        queries, actions = audit.timeline(path)
        atlas.require(list(queries) == list(range(ep["policy_queries"])) and list(actions) == list(range(ep["timesteps"])),
                      "original action or query trace incomplete")
        hashes = [paired.hash_file(path), paired.hash_file(path.parent / "trajectory.jsonl")]
        for chunk in (0, 1):
            snapshot = path.parent / f"observations/chunk_{chunk:03d}.npz"
            q = queries[chunk]
            _, returned, _ = audit.replay.load_observation(audit.replay.Recording(snapshot, ep, q), np)
            start = q["timestep"]
            issued = [actions[t] for t in range(start, min(start + 50, len(actions)))]
            atlas.require(audit.matches_commands(issued, returned), "original snapshot and executed prefix differ")
            hashes.append(paired.hash_file(snapshot))
        fingerprints.append([seed, *hashes])
        cases[seed] = (ep, queries, hashes)
    atlas.require(atlas.digest_json(fingerprints) == panel_sha, "six original Development fingerprints differ")
    return protocol, cases


def check_server_process(runtime, variant, digest, port):
    # The shared scheduler already recognizes this live server PID throughout the trial.
    pid = int(os.environ.get("WSP_POLICY_PID") or (runtime / "failure_atlas" / trial.SERVER_MARKER).read_text().strip())
    argv = (Path("/proc") / str(pid) / "cmdline").read_bytes().decode().strip("\0").split("\0")
    atlas.require(any(v.endswith("/paired_eval.py") for v in argv) and "serve" in argv
                  and all(any(argv[i:i+2] == [flag, value] for i in range(len(argv) - 1)) for flag, value in
                          (("--variant", variant), ("--expected-sha", digest), ("--port", str(port)))),
                  "registered candidate server does not match this variant, digest and port")


def capture_first_two(factory, original_queries):
    def make(reference, _save):
        capture, ordinary = factory(reference, True), factory(reference, False)

        def evaluate(env, client, observation):
            chunk = env.chunk_index

            class MatchedNoise:
                def infer(self, request):
                    reply = client.infer(request)
                    if chunk in original_queries:
                        atlas.require(reply.get("wsp_noise") == original_queries[chunk]["noise"],
                                      f"candidate BF16 flow noise differs before action in query {chunk}")
                    return reply

            (capture if chunk < 2 else ordinary)(env, MatchedNoise(), observation)

        return evaluate
    return make


class OriginalInputCapture(locked.GuardedConnection):
    def verify_first_query(self, request):
        atlas.require(self.expected["initial_input_sha256"] is None and self.server_expected["variant"] == "original"
                      and self.server_expected["model_sha256"] == paired.SOURCE_SHA,
                      "Only an unedited reference rollout can establish its first observation")
        self.expected["initial_input_sha256"] = locked.input_digests(request)
        super().verify_first_query(request)


def evaluate(args, reference, original_protocol, case, identity, server, compiler, folder, record_original_input=False):
    ep, original_queries, hashes = case
    seed = ep["actual_seed"]
    cli = SimpleNamespace(lingbot_root=args.runtime_root / "lingbot-vla", robotwin_root=args.runtime_root / "RoboTwin",
                          tasks=[TASK], seed=32, episodes=100, setting=ep["setting"], instruction_type=ep["instruction_type"],
                          checkpoint_revision=reference.CHECKPOINT_REVISION, port=args.port, host="127.0.0.1",
                          connect_timeout=120, inference_timeout=180, output_dir=folder / "candidate")
    live = reference.run_protocol(cli)
    atlas.require(all(original_protocol.get(k) == v for k, v in live.items()), "live official evaluator differs")
    cli.episodes = 1
    cli.output_dir.mkdir(parents=True, exist_ok=True)
    protocol = {**live, "arm": identity, "checkpoint": args.variant,
                "checkpoint_revision_expected_on_server": "sha256:" + args.candidate_sha256,
                "episodes_per_task": 1, "initial_candidate_seed": seed, "evaluation_purpose": "observed_weight_trial",
                "specialty_diagnostic": SCHEMA, "original_panel_sha256": args.panel_sha,
                "source_original_episode_sha256": hashes[0], "candidate_compiler": compiler,
                "trial_runner_sha256": paired.hash_file(Path(__file__).resolve())}
    journal = reference.Journal(cli, protocol)
    q0 = original_queries[0]
    gate = {"schema": SCHEMA, "task": TASK, "actual_seed": seed, "setup_episode_index": ep["episode_index"],
            "initial_input_sha256": None if record_original_input else q0["input_sha256"],
            "first_chunk_flow_seed": q0["noise"]["seed"],
            "instruction_sha256": hashlib.sha256(ep["instruction"].encode()).hexdigest(),
            "source_episode_sha256": hashes[0], "variant": args.variant, "model_sha256": args.candidate_sha256}
    if not journal.records[TASK]:
        evaluator, client = reference.load_evaluator(cli)
        check_noise = {} if record_original_input else original_queries
        connect = patch.object(locked, "GuardedConnection", OriginalInputCapture) if record_original_input else nullcontext()
        with connect, patch.object(paired, "query_hook", capture_first_two(paired.query_hook, check_noise)):
            locked.evaluate_one(reference, evaluator, client, cli, journal, gate, server)
    elif record_original_input:
        stored, = journal.records[TASK]
        receipt = journal.root / stored["trajectory"]
        gate["initial_input_sha256"] = atlas.read_object(receipt.parent / "first-query-gate.json")["initial_input_sha256"]
    locked.audit_commit(reference, journal, gate, server)
    candidate, = journal.records[TASK]
    scene_fields = ("setting", "instruction", "instruction_type", "scene_parameters", "step_limit")
    if not record_original_input:
        scene_fields += ("initial_head_rgb_sha256",)
    atlas.require(all(candidate[k] == ep[k] for k in scene_fields), "paired scenes differ")
    path = (journal.root / candidate["trajectory"]).parent / "episode.json"
    queries, actions = audit.timeline(path)
    atlas.require(list(queries) == list(range(candidate["policy_queries"])) and list(actions) == list(range(candidate["timesteps"])),
                  "candidate action or query trace incomplete")
    common = min(len(queries), len(original_queries))
    matching_noise = sum(queries[i]["noise"] == original_queries[i]["noise"] for i in range(common))
    if not record_original_input:
        atlas.require(common > 0 and matching_noise == common, "shared BF16 noise bytes differ")
    for i in range(min(2, len(queries))):
        snap = path.parent / f"observations/chunk_{i:03d}.npz"
        _, returned, _ = audit.replay.load_observation(audit.replay.Recording(snap, candidate, queries[i]), np)
        start = queries[i]["timestep"]
        atlas.require(audit.matches_commands([actions[t] for t in range(start, min(start + 50, len(actions)))], returned),
                      "candidate snapshot and issued commands differ")
    return {"seed": seed, "status": "paired", "original_success": ep["official_success"],
            "candidate_success": candidate["official_success"], "original_steps": ep["timesteps"],
            "candidate_steps": candidate["timesteps"], "source_episode_sha256": hashes[0],
            "candidate_episode_sha256": paired.hash_file(path), "matched_common_noise_queries": matching_noise,
            "identical_input_query_indices": [i for i in range(common) if queries[i]["input_sha256"] == original_queries[i]["input_sha256"]]}


def reports(args, rows):
    summary = {"schema": SCHEMA, "task": TASK, "variant": args.variant, "candidate_sha256": args.candidate_sha256,
               "original_panel_sha256": args.panel_sha, "requested_seeds": [s for s, _ in args.panel], "pairs": rows}
    atlas.write_report(summary, args.output_dir / "trial_summary.json")
    completed = {r["seed"]: r for r in rows if r["status"] == "paired"}
    groups = {}
    for success, name in ((False, "target"), (True, "protection")):
        selected = [completed[s] for s, orig in args.panel if orig == success and s in completed]
        groups[name] = {"planned": 3, "paired": len(selected), "candidate_successes": sum(r["candidate_success"] for r in selected)}
    quick = {k: v for k, v in summary.items() if k != "pairs"}
    for g, key in (("target", "repaired_of_3"), ("protection", "retained_of_3")):
        quick[key] = groups[g]["candidate_successes"] if groups[g]["paired"] == 3 else None
    quick.update(complete=len(completed) == 6, groups=groups, scenes=rows,
                 unpaired=[r for r in rows if r["status"] != "paired"],
                 pending=[s for s, _ in args.panel if s not in {r["seed"] for r in rows}])
    quick["headline"] = (f"修复 {quick['repaired_of_3']}/3，保持 {quick['retained_of_3']}/3"
                         if quick["complete"] else "配对尚未全部完成")
    atlas.write_report(quick, args.output_dir / "quick_pair_summary.json")
    return quick


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-root", type=Path)
    parser.add_argument("--development-root", type=Path)
    parser.add_argument("--same-device-original", type=Path, help="Verified fresh originals from this policy GPU")
    parser.add_argument("--panel-file", type=Path, help="Frozen six-scene Development panel with original fingerprint SHA")
    parser.add_argument("--first-seed", type=int, help="Evaluate this seed first within the fixed panel")
    parser.add_argument("--source-only", action="store_true", help="verify the six archived originals without a policy server")
    parser.add_argument("--variant")
    parser.add_argument("--candidate-sha256")
    parser.add_argument("--candidate-receipt", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--port", default=8042, type=int)
    parser.add_argument("--lane-timeout", default=3600., type=float)
    parser.add_argument("--server-ready-timeout", default=360., type=float)
    args = parser.parse_args()
    if args.runtime_root:
        args.runtime_root = args.runtime_root.resolve()
    if not args.development_root and not args.runtime_root:
        parser.error("provide --runtime-root or --development-root")
    development = (args.development_root or args.runtime_root / "failure_atlas/alarmclock_development").resolve()
    args.panel, args.panel_sha = load_panel(args.panel_file)
    if args.first_seed is not None and args.first_seed not in {seed for seed, _ in args.panel}:
        parser.error("The first seed must belong to the fixed panel")
    protocol, cases = sources(development, args.panel, args.panel_sha)
    original_gpu_uuid = None
    if args.same_device_original:
        from collect_alarmclock_paired_original import read_references

        cases, args.panel_sha, evidence, _ = read_references(args.same_device_original, protocol, cases,
                                                            args.panel, args.panel_sha)
        args.panel = tuple((s, cases[s][0]["official_success"]) for s, _ in args.panel)
        atlas.require(sum(s for _, s in args.panel) == 3, "Fresh originals do not fill the three-per-group panel")
        original_gpu_uuid = evidence["gpu_uuid"]
    if args.source_only:
        print(json.dumps({"task": TASK, "panel_sha256": args.panel_sha, "verified_originals": list(cases)}))
        return 0
    if not (args.runtime_root and args.output_dir and args.candidate_receipt and args.variant and
            re.fullmatch(r"[a-z][a-z0-9_]+", args.variant) and args.variant != "original" and
            atlas.is_sha256(args.candidate_sha256) and args.candidate_sha256 != paired.SOURCE_SHA and
            0 < args.port < 65536 and args.port != 8040 and args.lane_timeout > 0 and args.server_ready_timeout >= 0):
        parser.error("provide a separate candidate port, identity, receipt and output directory")
    args.output_dir = args.output_dir.resolve()
    for protected in (development, *(args.runtime_root / v for v in ("model", "lingbot-vla", "RoboTwin"))):
        atlas.require(not (args.output_dir.is_relative_to(protected) or protected.is_relative_to(args.output_dir)),
                      "candidate output overlaps protected inputs")
    atlas.require(shutil.which("ffmpeg"), "the official video encoder is unavailable")
    compiler = trial.verify_candidate_receipt(args.candidate_receipt.resolve(), args.candidate_sha256)
    reference = paired.load_phase1(locked.WSP / "phase1/phase1_eval.py")
    identity = paired.artifact_identity(args.variant, args.candidate_sha256)
    server = {**identity, "lingbot_commit": reference.LINGBOT_REVISION, "policy_precision": "bfloat16"}
    if original_gpu_uuid is not None:
        server["gpu_uuid"] = original_gpu_uuid
    args.output_dir.mkdir(parents=True, exist_ok=True)
    root = Path.cwd()
    rows = []
    check_server_process(args.runtime_root, args.variant, args.candidate_sha256, args.port)
    start = time.monotonic()
    with reference.run_lock(args.output_dir), trial.candidate_lane({"runtime": args.runtime_root}, reference, args.lane_timeout):
        prior = args.output_dir / "trial_summary.json"
        if prior.is_file():
            old = atlas.read_object(prior)
            atlas.require((old.get("schema"), old.get("variant"), old.get("candidate_sha256"), old.get("original_panel_sha256"))
                          == (SCHEMA, args.variant, args.candidate_sha256, args.panel_sha), "different trial already owns this output")
        print(f"Candidate lane ready after {time.monotonic()-start:.3f}s", flush=True)
        if args.server_ready_timeout:
            start = time.monotonic()
            trial.wait_for_candidate(args.port, args.server_ready_timeout)
            print(f"Candidate server ready after {time.monotonic()-start:.3f}s after lane reservation", flush=True)
        execution_order = sorted(args.panel, key=lambda scenario: scenario[0] != args.first_seed)
        for seed, _ in execution_order:
            folder = args.output_dir / f"seed{seed}"
            try:
                check_server_process(args.runtime_root, args.variant, args.candidate_sha256, args.port)
                row = evaluate(args, reference, protocol, cases[seed], identity, server, compiler, folder)
                atlas.write_report(row, folder / "comparison.json")
            except Exception as error:
                row = {"seed": seed, "status": "infrastructure_or_pairing_error", "error": f"{type(error).__name__}: {error}"}
            finally:
                os.chdir(root)
            rows.append(row)
            quick = reports(args, rows)
            print(json.dumps(row, ensure_ascii=False), flush=True)
    print(json.dumps(quick, ensure_ascii=False), flush=True)
    return int(not quick["complete"])


if __name__ == "__main__":
    raise SystemExit(main())
