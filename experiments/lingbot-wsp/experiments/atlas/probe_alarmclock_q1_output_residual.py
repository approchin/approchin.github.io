#!/usr/bin/env python3
"""Measure whether a late action-expert output residual carries the Q1 key-swap effect."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from alarmclock_observation_probe import MIN_SHIFT_MM, assemble
from alarmclock_prefix_probe import REPAIR_COMPONENTS, run_branch
from alarmclock_readout_ablation import ARM_SLICES
from measure_alarmclock import analyze, arms_from_urdf
from probe_phase import original_policy
from replay_alarmclock_q1_counterfactual import GUARD_MM, LATE, Q1, START, captures_root, read_pairs
from audit_capture import episodes, replay
from run_locked_scene import input_digests
from summarize import digest_json, require, write_report


TASK = "click_alarmclock"
PAIRS = ((3300014, 3300013), (3300037, 3300032))
KEY_LAYERS, KEY_FIELDS = REPAIR_COMPONENTS["late_keys"]
ACTION_ROWS = slice(1 + LATE[0], 2 + LATE[-1])


def read_anchors(args, arms):
    seeds = [seed for pair in PAIRS for seed in pair]
    verified, receipts = read_pairs(args.paired_root, args.original_root, args.candidate_receipt, seeds)
    anchors = {}
    for row, original, _, _ in verified:
        seed = row["seed"]
        episode_path, _ = episodes(captures_root(args.original_root, seed), TASK)[seed]
        folder = episode_path.parent
        raw = {name: (folder / name).read_bytes()
               for name in ("episode.json", "atlas.json", "trajectory.jsonl", "physics.jsonl.gz")}
        physics = {"exclusions": []}
        analyze(physics, raw, arms)
        query = original.queries[Q1]
        anchor = physics.get("q1", {})
        require(anchor.get("physically_closed_at_input") and anchor["input_after_action"] == START - 1
                and not anchor["earlier_alarm_contact"] and anchor["input_sha256"] == query["input_sha256"]
                and anchor["noise_sha256"] == query["noise"]["sha256"], f"Missing pre-contact physical Q1 anchor for {seed}")
        record = replay.Recording(folder / "observations/chunk_001.npz", original.episode, query)
        observation = original.request, original.commands, query["noise"]["seed"]
        proof = {"seed": seed, "native_q1_executed_commands": original.used, "official_success": row["original_success"],
                 "asset": record.asset, "source_sha256": original.hashes, "q1_noise": query["noise"], "physical_anchor": anchor,
                 "physics_sha256": hashlib.sha256(raw["physics.jsonl.gz"]).hexdigest(), "contacts": physics["contacts"]}
        anchors[seed] = (record, observation, original.server, proof)
    return anchors, receipts


def replay_projection(server, projection, record, observation, torch, device, *, donor=None, residual=None):
    """Read one o_proj before its skip connection or inject a fixed residual at two output rows."""
    require(donor is None or residual is None, "Run key swapping and output injection in separate branches")
    inputs, projected = [], []
    if residual is not None:
        require(residual.shape == (replay.DENOISE_STEPS, len(LATE), 768) and np.isfinite(residual).all(),
                "Invalid fixed output residual")
        residual = torch.as_tensor(residual, device=projection.weight.device, dtype=torch.float32)

    def hook(_module, arguments, output):
        step = len(inputs)
        value = arguments[0]
        require(step < replay.DENOISE_STEPS and tuple(value.shape) == (1, START + 1, 2048)
                and tuple(output.shape) == (1, START + 1, 768) and output.dtype == torch.bfloat16,
                "Expected one native BF16 action-expert o_proj per Euler step, including its state row")
        inputs.append(replay.tensor_array(value[0, ACTION_ROWS]).copy())
        projected.append(replay.tensor_array(output[0, ACTION_ROWS]).copy())
        if residual is not None:
            changed = output.clone()
            rows, delta = output[0, ACTION_ROWS], residual[step]
            changed[0, ACTION_ROWS] = torch.where(delta != 0, (rows.float() + delta).to(output.dtype), rows)
            return changed

    handle = projection.register_forward_hook(hook)
    try:
        if donor is None:
            commands, _ = replay.replay_once(server, record, observation, (), torch, np, device, False)
        else:
            commands, _ = run_branch(server, record, observation, torch, device, donor, KEY_LAYERS, KEY_FIELDS)
    finally:
        handle.remove()
    require(len(inputs) == replay.DENOISE_STEPS, "Incomplete action-expert output projection trace")
    before, output = np.stack(inputs), np.stack(projected)
    require(np.isfinite(before).all() and np.isfinite(output).all(), "Non-finite output projection trace")
    return commands, before, output


def motion(commands, arms, used):
    return np.asarray([[(arm.forward(command[ARM_SLICES[side]])[0] @ arm.tcp_offset)[:3, 3]
                        for command in commands[:used]] for side, arm in arms.items()]) * 1000


def effects(reference, treated, arms, used):
    native = motion(reference, arms, used)
    delta = motion(treated, arms, used) - native
    distances = np.linalg.norm(delta, axis=-1)
    left_late = delta[0, LATE, 2]
    return {"left_z_delta_mm_at_t55_t56": left_late.tolist(),
            "left_late_mean_absolute_z_delta_mm": float(left_late.mean()),
            "left_late_mean_z_delta_relative_to_t50_mm": float(left_late.mean() - delta[0, 0, 2]),
            "native_left_late_mean_z_relative_to_t50_mm": float(native[0, LATE, 2].mean() - native[0, 0, 2]),
            "first_command_both_arms_max_tcp_delta_mm": float(distances[:, 0].max()),
            "right_arm_max_tcp_delta_mm": float(distances[1].max()),
            "both_arms_max_tcp_delta_mm": float(distances.max()),
            "target_first_and_right_guard_pass": bool(max(distances[:, 0].max(), distances[1].max()) <= GUARD_MM),
            "normal_both_arms_guard_pass": bool(distances.max() <= GUARD_MM)}


def measure_pair(server, projection, torch, device, arms, anchors, failure_seed, normal_seed, output):
    failure, failure_obs, _, failure_proof = anchors[failure_seed]
    normal, normal_obs, _, normal_proof = anchors[normal_seed]
    require(failure.arm == normal.arm == "left" and failure.asset == normal.asset
            and failure.episode["official_success"] is False and normal.episode["official_success"] is True,
            "Anchors must be the matched left-arm failure and success")
    failure_used = failure_proof["native_q1_executed_commands"]
    normal_used = normal_proof["native_q1_executed_commands"]
    shared = min(failure_used, normal_used)
    require(shared > max(LATE), "Both anchors must have executed both measured late actions")

    native, native_input, native_output = replay_projection(server, projection, failure, failure_obs, torch, device)
    matched_normal, _ = replay.replay_once(server, normal, normal_obs, (), torch, np, device, False)
    require(native.tobytes() == failure_obs[1].tobytes() and matched_normal.tobytes() == normal_obs[1].tobytes(),
            "The original failure and normal must reproduce the full archived native Q1 actions byte for byte")
    mixed = assemble([normal_obs, failure_obs], (0, 1, 1, 1))
    donor_commands, donor = run_branch(server, failure, mixed, torch, device)
    key_drive, donor_input, donor_output = replay_projection(server, projection, failure, failure_obs, torch, device, donor=donor)
    residual = donor_output - native_output
    del donor
    sham, _, _ = replay_projection(server, projection, failure, failure_obs, torch, device, residual=np.zeros_like(residual))
    require(sham.tobytes() == native.tobytes(), "Zero-residual sham changed the original Q1 reply")
    treated, _, _ = replay_projection(server, projection, failure, failure_obs, torch, device, residual=residual)
    normal_transfer, _, _ = replay_projection(server, projection, normal, normal_obs, torch, device, residual=residual)
    key_effect, residual_effect = (effects(native, branch, arms, failure_used) for branch in (key_drive, treated))
    protection = effects(matched_normal, normal_transfer, arms, normal_used)
    file = output / f"q1_{failure_seed}_{normal_seed}.npz"
    np.savez_compressed(file, failure_native=native, normal_native=matched_normal, donor_rgb_response=donor_commands,
                        failure_late_keys=key_drive, failure_zero_sham=sham, failure_residual_only=treated,
                        normal_forced_residual=normal_transfer, native_o_proj_input=native_input,
                        key_swap_o_proj_input=donor_input, native_o_proj_output=native_output,
                        key_swap_o_proj_output=donor_output, injected_residual=residual)
    return {"failure": failure_proof, "matched_normal": normal_proof, "shared_executed_commands": shared,
            "failure_guard_executed_commands": failure_used, "normal_guard_executed_commands": normal_used,
            "donor_prefill_input_sha256": input_digests({**mixed[0], "wsp_noise_seed": mixed[2]}),
            "native_failure_and_normal_byte_exact": True,
            "zero_residual_byte_exact": True, "late_keys_reference": key_effect, "output_residual": residual_effect,
            "matched_normal_forced_transfer": protection,
            "late_keys_reference_reduces_z": key_effect["left_late_mean_absolute_z_delta_mm"] <= -MIN_SHIFT_MM,
            "residual_reduces_z_and_passes_target_guards": residual_effect["left_late_mean_absolute_z_delta_mm"] <= -MIN_SHIFT_MM
            and residual_effect["target_first_and_right_guard_pass"], "raw_artifact": file.name,
            "raw_artifact_sha256": replay.hash_file(file)}


def run(args):
    import torch

    urdf, output = args.urdf.resolve(), args.output.resolve()
    arms = arms_from_urdf(urdf)
    require(not output.exists(), "Choose a new residual probe output path")
    anchors, receipts = read_anchors(args, arms)
    environments = [anchor[2] for anchor in anchors.values()]
    device = torch.cuda.current_device()
    hardware = {"gpu_uuid": str(torch.cuda.get_device_properties(device).uuid),
                "torch": str(torch.__version__), "cuda": torch.version.cuda}
    require(all(all(env[key] == value for key, value in hardware.items()) for env in environments),
            "Replay must use the archived L4 accelerator and Torch/CUDA environment")
    server, device, revision = original_policy(args.lingbot_root, args.checkpoint, torch)
    projection = server.vla.model.qwenvl_with_expert.qwen_expert.model.layers[args.layer].self_attn.o_proj
    require(tuple(projection.weight.shape) == (768, 2048), "Unexpected official action-expert output projection")
    report = {"schema": "wsp-alarmclock-q1-o-proj-residual-v1", "task": TASK, "original_sha256": replay.SOURCE_SHA,
              "lingbot_git": revision, "runtime": hardware, "receipts": receipts, "query_index": Q1,
              "source_probe_sha256": replay.hash_file(Path(__file__).resolve()), "urdf_sha256": replay.hash_file(urdf),
              "injected_expert_layer": args.layer, "injected_action_indices": LATE,
              "injected_suffix_rows": list(range(ACTION_ROWS.start, ACTION_ROWS.stop)),
              "source_key_layers": list(KEY_LAYERS), "directional_z_threshold_mm": MIN_SHIFT_MM, "tcp_guard_mm": GUARD_MM,
              "scope": "Fixed archived inputs and command FK. A forced projected residual tests single-layer sufficiency; its source includes the full late-key drive and preceding Euler updates. The matched normal receives the same forced residual."}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".alarmclock-o-proj-", dir=output.parent) as work:
        stage = Path(work) / "report"
        stage.mkdir()
        report["pairs"] = [measure_pair(server, projection, torch, device, arms, anchors, failure, normal, stage)
                           for failure, normal in PAIRS]
        report["content_sha256"] = digest_json(report)
        write_report(report, stage / "counterfactual.json")
        stage.rename(output)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("original-root", "paired-root", "lingbot-root", "checkpoint", "urdf", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--candidate-receipt", type=Path)
    parser.add_argument("--layer", type=int, choices=tuple(KEY_LAYERS), default=35)
    args = parser.parse_args()
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.resolve())
    if args.candidate_receipt is None:
        args.candidate_receipt = args.paired_root.parent / "weights/candidate_receipt.json"
    report = run(args)
    print(json.dumps({"report": str(args.output / "counterfactual.json"), "content_sha256": report["content_sha256"]}))
