#!/usr/bin/env python3
"""Test Astra's readout direction on fixed original Development observations."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from audit_capture import audit_development, replay
from measure_alarmclock import TASK, arms_from_urdf
from probe_phase import original_policy
from summarize import read_object, require, write_report


FAILED, SUCCEEDED = 3300018, 3300029
ASSETS = ("046_alarm-clock/base1", "046_alarm-clock/base3")
TOKENS = 10
SCALE = 0.25
MINIMUM_TARGET_SHIFT_MM = 3.0
MAXIMUM_PROTECTED_SHIFT_MM = 0.5
MAXIMUM_NO_OP_DIFFERENCE_MM = 0.01
ARM_SLICES = {"left": slice(0, 6), "right": slice(7, 13)}
EXPECTED_GROUPS = {"rising_failure": 14, "early_prefix": 5, "success": 13, "other_failure": 3,
                   "non_rising_failure": 2}


def fit_direction(directory, rows):
    traces = []
    for seed, success in ((FAILED, False), (SUCCEEDED, True)):
        row = rows[(TASK, seed, 1)]
        require(row["arm"] == "right" and row["asset"] == ASSETS[0] and row["official_success"] is success,
                "Wrong original discovery pair")
        artifact = directory / row["activation_artifact"]
        require(replay.hash_file(artifact) == row["activation_sha256"], "Discovery readout trace hash differs")
        with np.load(artifact, allow_pickle=False) as data:
            trace = data["readout_input"].astype(np.float64)
        require(trace.shape == (replay.DENOISE_STEPS, TOKENS, 768) and np.isfinite(trace).all(),
                "Unexpected readout trace dimensions")
        traces.append(trace)
    failed, succeeded = traces
    first = np.stack((failed[-1, 0], succeeded[-1, 0]))
    delta = failed[-1, TOKENS - 1] - succeeded[-1, TOKENS - 1]
    _, singular, vectors = np.linalg.svd(first, full_matrices=False)
    cutoff = singular[0] * np.finfo(np.float64).eps * max(first.shape)
    basis = vectors[singular > cutoff]
    coefficients = np.sum(basis * delta, axis=1)
    orthogonal = delta - np.sum(coefficients[:, None] * basis, axis=0)
    norm = float(np.sqrt(np.sum(orthogonal ** 2)))
    require(norm > max(1.0, float(np.sqrt(np.sum(delta ** 2)))) * np.finfo(np.float64).eps * 768,
            "The discovery contrast has no measurable component orthogonal to the first tokens")
    direction = orthogonal / norm
    return direction, {"discovery_failed_seed": FAILED, "discovery_successful_seed": SUCCEEDED,
                       "euler_call_zero_based": replay.DENOISE_STEPS - 1, "late_token_zero_based": TOKENS - 1,
                       "discovery_success_executed_late_token":
                           rows[(TASK, SUCCEEDED, 1)]["episode_steps"] - rows[(TASK, SUCCEEDED, 1)]["timestep"] >= TOKENS,
                       "first_token_span_rank": len(basis), "projected_contrast_norm": norm,
                       "max_dot_with_first_token": float(np.abs(np.sum(first * direction, axis=1)).max())}


def tcp_points(commands, arms):
    return np.stack([np.stack([(arms[side].forward(action[joints])[0] @ arms[side].tcp_offset)[:3, 3]
                               for action in commands[:TOKENS]]) for side, joints in ARM_SLICES.items()])


def replay_branch(server, record, observation, torch, device, layer, direction, projected, scale):
    calls = []

    def intervention(_module, inputs, output):
        hidden = inputs[0]
        require(tuple(hidden.shape) == (1, replay.ACTION_STEPS, 768)
                and tuple(output.shape) == (1, replay.ACTION_STEPS, 75), "Unexpected original readout shape")
        amplitude = (hidden.float() * direction).sum(dim=-1, keepdim=True)
        effective = output.float() + scale * amplitude * projected
        calls.append(output.shape[1])
        return effective.to(dtype=output.dtype)

    handle = layer.register_forward_hook(intervention) if scale else None
    try:
        commands, _ = replay.replay_once(server, record, observation, (), torch, np, device, False)
    finally:
        if handle is not None:
            handle.remove()
    if scale:
        require(calls == [replay.ACTION_STEPS] * replay.DENOISE_STEPS,
                "The signed intervention did not reach every Euler call and action token")
    return commands


def group(key, case):
    if key[2] == 0:
        return "early_prefix"
    if case["official_success"]:
        return "success"
    if (case["eligible"] and case["window"]["raw_rise_over_10mm"]
            and case["q1"]["physically_closed_at_input"] and not case["q1"]["earlier_alarm_contact"]):
        return "rising_failure"
    return "non_rising_failure" if case["eligible"] else "other_failure"


def run(args):
    import torch

    output = args.output.resolve()
    require(not output.exists(), "Choose a new offline ablation output directory")
    review = read_object(args.astra_review)
    require(review["status"] == "completed" and review["model"].startswith("gpt-6.2-astra") and review["output"],
            "A completed Astra mechanism review is required")
    probe = args.probe.resolve()
    manifest = read_object(probe / "probe_manifest.json")
    require(manifest["original_sha256"] == replay.SOURCE_SHA and manifest["scope"] == "development capture"
            and manifest["terminal_action_tokens"] == TOKENS, "Wrong original activation cohort or token window")
    rows = {(row["task"], row["scene_seed"], row["chunk_index"]): row for row in manifest["recordings"]}
    require(len(rows) == len(manifest["recordings"]) == 37 and {key[2] for key in rows} == {0, 1}
            and all(x["saved_actions_exact"] for x in rows.values()),
            "All 37 exact original replay records are required")
    diagnostic = read_object(args.diagnosis)
    cases = {row["actual_seed"]: row for row in diagnostic["episodes"]}
    require(len(cases) == len(diagnostic["episodes"]) == 32 and {key[1] for key in rows if key[2] == 1} == cases.keys(),
            "Original physical and activation cohorts differ")
    _, verified = audit_development(args.capture.resolve(), [TASK], 32)
    origins = {}
    for key, row in rows.items():
        record = verified[key]
        case = cases[key[1]]
        require(replay.hash_file(record.path) == row["snapshot_sha256"] and row["asset"] == case["asset"]
                and row["arm"] == case["side"] and row["official_success"] == case["official_success"],
                f"Original snapshot or physical annotation differs for {key}")
        origins[key] = record, replay.load_observation(record, np)
    require(Counter(group(key, cases[key[1]]) for key in origins) == EXPECTED_GROUPS,
            "The frozen target and protection groups do not match the 37-query cohort")
    vector, fit = fit_direction(probe, rows)
    arms = arms_from_urdf(args.urdf)
    server, device, revision = original_policy(args.lingbot_root, args.checkpoint, torch)
    layer = server.vla.model.action_out_proj
    require(tuple(layer.weight.shape) == (75, 768), "Unexpected original action projection matrix")
    direction = torch.as_tensor(vector, dtype=torch.float32, device=layer.weight.device)
    projected = layer.weight.detach().float() @ direction
    output.mkdir(parents=True)
    with (output / "discovery_direction.npz").open("xb") as stream:
        np.savez_compressed(stream, direction=vector, projected_original=projected.cpu().numpy())

    outcomes = []
    for key, (record, observation) in origins.items():
        seed, chunk = key[1:]
        case = cases[seed]
        role = group(key, case)
        actual = replay_branch(server, record, observation, torch, device, layer, direction, projected, 0)
        baseline = tcp_points(actual, arms)
        no_op_shift = float(np.linalg.norm(baseline - tcp_points(observation[1], arms), axis=-1).max() * 1000)
        row = {"actual_seed": seed, "chunk_index": chunk, "asset": case["asset"], "arm": case["side"],
               "group": role, "protection_required": role != "other_failure",
               "official_original_success": case["official_success"],
               "originally_executed_tokens": min(TOKENS, record.episode["timesteps"] - record.query["timestep"]),
               "no_op_actions_exact": actual.tobytes() == observation[1].tobytes(), "no_op_max_tcp_error_mm": no_op_shift,
               "branches": {}}
        active_arm = tuple(arms).index(case["side"])
        for label, sign in (("subtract", -1), ("add", 1)):
            commands = replay_branch(server, record, observation, torch, device, layer, direction, projected, sign * SCALE)
            shifts = (tcp_points(commands, arms) - baseline) * 1000
            max_protected = float(np.linalg.norm(shifts[:, :1] if role == "rising_failure" else shifts, axis=-1).max())
            late_height = float(shifts[active_arm, 5:, 2].mean())
            row["branches"][label] = {"late_active_mean_z_mm": late_height, "max_protected_tcp_shift_mm": max_protected,
                                     "passes_protection": not row["protection_required"]
                                         or max_protected <= MAXIMUM_PROTECTED_SHIFT_MM,
                                     "passes_target": role != "rising_failure" or sign * late_height >= MINIMUM_TARGET_SHIFT_MM,
                                     "tcp_delta_xyz_mm": {side: shifts[i].tolist() for i, side in enumerate(arms)},
                                     "joint_delta_rad": {side: (commands[:TOKENS, j] - actual[:TOKENS, j]).tolist()
                                                         for side, j in ARM_SLICES.items()}}
        outcomes.append(row)
        print(f"Exact replay and signed readout measures {seed}/{chunk}: {role}", flush=True)
    sizes = Counter(row["group"] for row in outcomes)
    target_assets = {row["asset"] for row in outcomes if row["group"] == "rising_failure"}
    coverage = target_assets == set(ASSETS) and all(sizes[label] > 0 for label in (
        "early_prefix", "success", "non_rising_failure"))
    passed = coverage and all(row["no_op_max_tcp_error_mm"] <= MAXIMUM_NO_OP_DIFFERENCE_MM
                              and all(b["passes_target"] and b["passes_protection"] for b in row["branches"].values())
                              for row in outcomes)
    write_report({"schema": "wsp-alarmclock-fixed-input-readout-v1", "astra_review_id": review["id"],
                  "purpose": "offline fixed-input diagnostic", "original_sha256": replay.SOURCE_SHA,
                  "lingbot_revision": revision, "direction_fit": fit, "readout_scale": SCALE, "query_count": len(outcomes),
                  "group_counts": dict(sizes), "coverage_passed": coverage, "authorization_passed": passed,
                  "returned_command_tokens_measured": TOKENS,
                  "criteria": {"target_mean_signed_shift_mm": MINIMUM_TARGET_SHIFT_MM,
                               "protected_max_shift_mm": MAXIMUM_PROTECTED_SHIFT_MM,
                               "no_op_max_error_mm": MAXIMUM_NO_OP_DIFFERENCE_MM},
                  "outcomes": outcomes}, output / "readout_ablation_result.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "probe", "diagnosis", "astra-review", "urdf", "lingbot-root", "checkpoint", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    run(parser.parse_args())
