#!/usr/bin/env python3
"""Cross two archived original L4 Alarm Clock Q1 inputs and their two recorded noises."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from alarmclock_observation_probe import assemble
from audit_capture import replay
from measure_alarmclock import arms_from_urdf
from probe_alarmclock_q1_output_residual import motion, read_anchors
from probe_phase import original_policy
from run_locked_scene import input_digests
from summarize import digest_json, require, write_report


PAIRS = {
    "button_relative": (3300037, 3300032),
    "nearest_world": (3300014, 3300013),
}
BRANCHES = ((0, 0), (1, 1), (0, 1), (1, 0))
FIRST = replay.ACTION_STEPS
COUNT = 5
SCHEMA = "wsp-alarmclock-q1-two-input-two-noise-v1"


def command_stats(arms, commands):
    require(commands.shape == (FIRST, 14) and commands.dtype == np.float32 and np.isfinite(commands).all(),
            "Expected a complete finite original action chunk")
    xyz = motion(commands, arms, COUNT)
    arms_stats = {arm: {"first_five_wrist_xyz_mm": points.tolist(),
                       "mean_first_five_z_minus_first_mm": float(points[:, 2].mean() - points[0, 2])}
                  for arm, points in zip(arms, xyz, strict=True)}
    return {"full_action_f32_sha256": hashlib.sha256(commands.tobytes()).hexdigest(), "wrist": arms_stats}


def prepare(args):
    arms = arms_from_urdf(args.urdf)
    anchors, receipts = read_anchors(args, arms)
    seeds = PAIRS[args.pair]
    cases = [anchors[seed] for seed in seeds]
    records, observations, servers, proofs = zip(*cases, strict=True)
    require(records[0].asset == records[1].asset and records[0].arm == records[1].arm == "left"
            and [p["official_success"] for p in proofs] == [False, True]
            and all(p["native_q1_executed_commands"] >= COUNT for p in proofs),
            "Expected the same-asset failure and success with five verified executed Q1 commands")
    require(observations[0][2] != observations[1][2] and proofs[0]["q1_noise"]["sha256"] != proofs[1]["q1_noise"]["sha256"],
            "The two recorded BF16 noise draws must differ")
    runtime = {key: servers[0][key] for key in ("gpu_uuid", "torch", "cuda")}
    require(all(server["gpu_name"] == "NVIDIA L4" and all(server[k] == v for k, v in runtime.items()) for server in servers),
            "Source packets must come from the same original L4 runtime")

    cases = []
    for recipient, noise_source in BRANCHES:
        fixed = assemble(observations, (recipient, recipient, recipient, noise_source))
        request, _, noise_seed = fixed
        query = records[noise_source].query
        hashes = input_digests({**request, "wsp_noise_seed": noise_seed})
        require(hashes == records[recipient].query["input_sha256"]
                and request["task"] == records[recipient].episode["instruction"] and noise_seed == query["noise"]["seed"],
                "An assembled input differs in cameras, state, instruction or requested noise")
        receipt = {"observation_seed": seeds[recipient], "noise_source_seed": seeds[noise_source],
                   "native": recipient == noise_source, "observation_packet_sha256": proofs[recipient]["source_sha256"]["q1_packet"],
                   "instruction_sha256": hashlib.sha256(request["task"].encode()).hexdigest(),
                   "input_sha256": hashes, "noise": query["noise"]}
        cases.append((records[noise_source], fixed, observations[recipient][1], receipt))

    report = {"schema": SCHEMA, "task": "click_alarmclock", "query_index": 1, "pair": args.pair,
              "original_checkpoint_sha256": replay.SOURCE_SHA, "recorded_runtime": runtime,
              "probe_sha256": replay.hash_file(Path(__file__).resolve()), "urdf_sha256": replay.hash_file(args.urdf),
              "receipts": receipts, "source_cases": list(proofs),
              "action_indices": list(range(FIRST, FIRST + COUNT)), "planned_branches": [c[-1] for c in cases],
              "archived_native_commands": [{"seed": seed, **command_stats(arms, obs[1])}
                                           for seed, obs in zip(seeds, observations, strict=True)]}
    return arms, cases, report


def run(args):
    arms, cases, report = prepare(args)
    if args.source_only:
        report.update(mode="source_only", policy_forwards=0)
        return report

    import torch

    require(not args.output.exists(), "Choose a fresh noise-pair output path")
    device = torch.cuda.current_device()
    runtime = {"gpu_uuid": str(torch.cuda.get_device_properties(device).uuid),
               "torch": str(torch.__version__), "cuda": torch.version.cuda}
    require(runtime == report["recorded_runtime"], "Replay must use the archived original L4 runtime")
    server, device, revision = original_policy(args.lingbot_root, args.checkpoint, torch)
    rows, full = [], []
    for record, observation, archived_actions, receipt in cases:
        commands, _ = replay.replay_once(server, record, observation, (), torch, np, device, False)
        if receipt["native"]:
            require(commands.tobytes() == archived_actions.tobytes(), f"Native original action bytes differ for {receipt['observation_seed']}")
        full.append(commands)
        rows.append({**receipt, **command_stats(arms, commands)})

    differences = []
    seeds = PAIRS[args.pair]
    for noise_seed in seeds:
        pair = {r["observation_seed"]: r for r in rows if r["noise_source_seed"] == noise_seed}
        differences.append({"noise_source_seed": noise_seed, "failure_minus_normal_mean_first_five_z_mm": {
            arm: pair[seeds[0]]["wrist"][arm]["mean_first_five_z_minus_first_mm"]
            - pair[seeds[1]]["wrist"][arm]["mean_first_five_z_minus_first_mm"] for arm in arms}})

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".alarmclock-noise-pair-", dir=args.output.parent) as work:
        stage = Path(work) / "result"
        stage.mkdir()
        file = stage / "command_chunks.npz"
        np.savez_compressed(file, actions=np.stack(full), observation_seed=[r["observation_seed"] for r in rows],
                            noise_source_seed=[r["noise_source_seed"] for r in rows])
        report.update(mode="fixed_input_replay", lingbot_revision=revision, policy_forwards=len(rows),
                      native_action_byte_exact=True, branches=rows, same_noise_differences=differences,
                      actions_file=file.name, actions_file_sha256=replay.hash_file(file),
                      scope="The matched first five positions were executed in both archived originals. Counterfactual outputs are fixed-input command measurements.")
        report["content_sha256"] = digest_json(report)
        write_report(report, stage / "counterfactual.json")
        stage.rename(args.output)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("original-root", "paired-root", "urdf"):
        parser.add_argument("--" + flag, type=lambda value: Path(value).resolve(), required=True)
    for flag in ("candidate-receipt", "lingbot-root", "checkpoint", "output"):
        parser.add_argument("--" + flag, type=lambda value: Path(value).resolve())
    parser.add_argument("--pair", choices=tuple(PAIRS), default="button_relative")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--source-only", action="store_true")
    mode.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    if args.replay and not (args.lingbot_root and args.checkpoint and args.output):
        parser.error("--replay requires --lingbot-root, --checkpoint and --output")
    if args.candidate_receipt is None:
        args.candidate_receipt = args.paired_root.parent / "weights/candidate_receipt.json"
    report = run(args)
    if args.source_only:
        write_report(report, None)
    else:
        print(json.dumps({"report": str(args.output / "counterfactual.json"), "content_sha256": report["content_sha256"]}))
