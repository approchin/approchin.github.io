#!/usr/bin/env python3
"""Estimate first-action sensitivity to a single final-layer MLP activation."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from measure_alarmclock import arms_from_urdf
from summarize import EXPECTED_PROTOCOL, read_object, require, write_report


LAST_DENOISE = 9
FIRST_TOKEN = 0
DT_BF16 = -0.10009765625
RMS_EPS = 1e-6
FAILURE, DONOR = 3500017, 3500012
PROTECTION = (3200006, 3500000)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def native_case(folder, row):
    path = folder / row["activation_artifact"]
    require(row["saved_actions_exact"] and row["chunk_index"] == 1 and
            sha(path) == row["activation_sha256"], "Unverified original Q1 replay")
    with np.load(path, allow_pickle=False) as value:
        return {key: value[key].astype(float) for key in
                ("action", "down_input", "final_norm_input")}


def normal(residual, gamma):
    return residual * gamma / np.sqrt(np.mean(residual ** 2, axis=-1, keepdims=True) + RMS_EPS)


def influence(case, quantity, tensors, scale, arm):
    action = case["action"][FIRST_TOKEN, :6]
    flange, origins, axes = arm.forward(action)
    target = (flange @ arm.tcp_offset)[:3, 3]
    jacobian = np.cross(axes, target - origins).T

    def position(q):
        return (arm.forward(q)[0] @ arm.tcp_offset)[:3, 3]

    step = np.eye(6) * 1e-5
    numeric = np.column_stack([(position(action + h) - position(action - h)) / 2e-5 for h in step])
    error = float(np.max(np.abs(jacobian - numeric)))
    require(error < 1e-7, "Original left TCP Jacobian disagrees with finite differences")
    residual = case["final_norm_input"][LAST_DENOISE, FIRST_TOKEN]
    delta = quantity[:, None] * tensors["down"].T
    projected = (normal(residual + delta, tensors["gamma"]) - normal(residual, tensors["gamma"]))
    joint_changes = DT_BF16 * np.einsum("nh,oh->no", projected, tensors["out_weight"]) * scale
    xyz = 1000 * np.einsum("nj,kj->nk", joint_changes, jacobian)
    require(np.isfinite(xyz).all(), "Nonfinite readout estimate")
    return xyz, error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("probe", "stats", "urdf", "motion", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    manifest = args.probe / "probe_manifest.json"
    audit = read_object(manifest)
    base = EXPECTED_PROTOCOL["base_sha256"]
    require(audit["original_sha256"] == base and audit["raw_layers"] == [35] and
            len(audit["recordings"]) == 24, "Expected twenty-four pinned original Q1 cases")
    receipt = read_object(args.probe / "frozen_action_expert_slice_receipt.json")
    weight_file = args.probe / "frozen_action_expert_slice.npz"
    require(receipt["base_checkpoint_sha256"] == base and receipt["npz_sha256"] == sha(weight_file),
            "Weight slice differs from the original extraction receipt")
    with np.load(weight_file, allow_pickle=False) as saved:
        tensors = {key: saved[key].astype(float) for key in ("down", "gamma", "out_weight")}
    motion = {r["seed"]: r for r in read_object(args.motion)["scenes"]}
    sample = {FAILURE: "empty_left", DONOR: "normal_hold", PROTECTION[0]: "empty_left",
              PROTECTION[1]: "normal_hold"}
    rows = {r["scene_seed"]: r for r in audit["recordings"]}
    require(all(motion[seed]["q2_state"] == expected for seed, expected in sample.items()),
            "Discovery pair or direction controls differ from the original physics")
    cases = {seed: native_case(args.probe, rows[seed]) for seed in sample}
    values = {seed: case["down_input"][LAST_DENOISE, FIRST_TOKEN] for seed, case in cases.items()}
    quantity = values[DONOR] - values[FAILURE]
    stats = read_object(args.stats)["norm_stats"]["action.arm.position"]
    scale = (np.array(stats["q99"][:6]) - np.array(stats["q01"][:6]) + 1e-6) / 2
    arm = arms_from_urdf(args.urdf)["left"]
    result = {seed: influence(case, quantity, tensors, scale, arm) for seed, case in cases.items()}
    xyz = {seed: response[0] for seed, response in result.items()}
    columns = np.linalg.norm(tensors["down"], axis=0)
    protection_contribution = columns * np.maximum.reduce(
        [np.max(np.abs(cases[seed]["down_input"]), axis=(0, 1)) for seed in PROTECTION])
    order = np.argsort(-xyz[FAILURE][:, 2], kind="stable")
    contribution_p10 = float(np.quantile(protection_contribution, 0.10))

    def describe(i):
        return {"unit": int(i), "add_to_activation": float(quantity[i]),
                "native_activations": {seed: float(v[i]) for seed, v in values.items()},
                "predicted_left_xyz_mm": {seed: v[i].tolist() for seed, v in xyz.items()},
                "protection_original_residual_norm_max": float(protection_contribution[i])}

    low = order[protection_contribution[order] <= contribution_p10]
    write_report({"schema": "wsp-bottle-expert-readout-screen-v1", "base_sha256": base,
                  "evidence_sha256": {"probe": sha(manifest), "motion": sha(args.motion),
                                      "stats": sha(args.stats), "urdf": sha(args.urdf)},
                  "scope": "Continuous readout estimate, with original BF16 values as inputs. No hooked counterfactual or simulation.",
                  "intervention": "Same single-unit donor-minus-failure activation difference applied to each original case at the last denoise call and first action token.",
                  "seeds": {"failure": FAILURE, "donor": DONOR, "protection": PROTECTION},
                  "units_screened": len(quantity), "maximum_tcp_jacobian_error_m_per_rad": max(v[1] for v in result.values()),
                  "largest_predicted_height_changes": [describe(i) for i in order[:12]],
                  "protection_contribution_p10": contribution_p10,
                  "lowest_contribution_decile": {"count": len(low), "largest_predicted_height_changes":
                                                  [describe(i) for i in low[:12]]}}, args.output)


if __name__ == "__main__":
    main()
