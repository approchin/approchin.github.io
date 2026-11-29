#!/usr/bin/env python3
"""Measure the Bell and Clock readout interaction on archived original flow states."""

import argparse
from collections import defaultdict
import io
import json
from pathlib import Path
import stat
import struct
import tarfile

import numpy as np

from analyze_bell_frozen_hidden_delta import (
    CANDIDATE, EARLY, HIDDEN, ORIGINAL, OBSERVED_SCOPES, UNITS, activation, bf16,
    load_edit, probe, read_actuator, sha,
)
from summarize import read_object, require, write_report
from write_bottle_q0_candidate import ACTIVE


CLOCK_V6 = "c8635d5a3cd9875927fe467479b62a87270dfd8476d75f2db2acc155f6b50fb4"
READOUT = "model.action_out_proj"


def load_clock_projection(archive, checkpoint):
    with tarfile.open(archive, "r:gz") as bundle:
        plan_data = bundle.extractfile("compiled_plan/edit_plan.json").read()
        patch_data = bundle.extractfile("weights/candidate_delta.npz").read()
        receipt = json.load(bundle.extractfile("weights/candidate_receipt.json"))
    require(receipt["base_sha256"] == ORIGINAL and receipt["edited_sha256"] == CLOCK_V6
            and receipt["plan_sha256"] == sha(plan_data) and receipt["patch_sha256"] == sha(patch_data),
            "Clock V6 patch identity differs")
    plan = json.loads(plan_data)
    require(plan["base_sha256"] == ORIGINAL, "Clock plan has a different original")
    require(not stat.S_IMODE(checkpoint.stat().st_mode) & 0o222, "Use the read-only original model")
    with checkpoint.open("rb") as stream:
        header_size, = struct.unpack("<Q", stream.read(8))
        require(0 < header_size < 16 * 1024**2, "Invalid safetensors header length")
        header = json.loads(stream.read(header_size))
        table = header[READOUT + ".weight"]
        require(table["dtype"] == "F32" and table["shape"] == [75, HIDDEN], "Unexpected readout tensor")
        start, stop = table["data_offsets"]
        absolute = 8 + header_size + start
        stream.seek(absolute)
        base = np.frombuffer(stream.read(stop - start), dtype="<f4").reshape(75, HIDDEN)
        bias_metadata = header.get(READOUT + ".bias")
        bias = np.zeros(75)
        if bias_metadata is not None:
            require(bias_metadata["dtype"] == "F32" and bias_metadata["shape"] == [75], "Unexpected readout bias")
            lo, hi = bias_metadata["data_offsets"]
            stream.seek(8 + header_size + lo)
            bias = bf16(np.frombuffer(stream.read(hi - lo), dtype="<f4")).astype(float)
    with np.load(io.BytesIO(patch_data), allow_pickle=False) as patch:
        offsets, before, after = (patch[key].copy() for key in ("offsets", "before", "after"))
    require(len(offsets) == len(before) == len(after) == receipt["changed_words"] == 3996,
            "Unexpected number of Clock readout replacements")
    indices = (offsets - absolute) // 4
    require(np.array_equal(4 * indices + absolute, offsets) and 0 <= indices.min()
            and indices.max() < base.size and len(np.unique(indices)) == len(indices),
            "Clock patch does not address distinct readout words")
    words_by_index = dict(zip(indices.tolist(), after.tolist()))
    for edit in plan["edits"]:
        require(edit["tensor"] == READOUT + ".weight" and edit["op"] == "sparse_set",
                "Clock V6 has an unexpected edit")
        for item in edit["entries"]:
            i, j = item["index"]
            word = np.float32(item["value"]).view(np.uint32).item()
            require(0 <= i < 75 and 0 <= j < HIDDEN and words_by_index.pop(i * HIDDEN + j) == word,
                    "Clock plan differs from its archived replacement")
    require(not words_by_index and np.array_equal(base.reshape(-1)[indices].view(np.uint32), before),
            "The archived Clock original words differ from the original model")
    edited = base.copy()
    edited.reshape(-1)[indices] = after.view(np.float32)
    w0, w1 = bf16(base), bf16(edited)
    require(np.count_nonzero(w0.view(np.uint32) != w1.view(np.uint32)) == receipt["bf16_changed_words"],
            "Effective Clock parameter count differs")
    return w0[ACTIVE].astype(float), w1[ACTIVE].astype(float), bias[ACTIVE], {
        "checkpoint_sha256": CLOCK_V6, "plan_sha256": receipt["plan_sha256"],
        "patch_sha256": receipt["patch_sha256"], "stored_words": len(indices),
        "effective_bf16_words": receipt["bf16_changed_words"], "has_readout_bias": bias_metadata is not None,
    }


def rms(x):
    return float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64) ** 2)))


def norm_bf16(x, gamma, epsilon):
    x = x.astype(np.float32)
    unit = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + np.float32(epsilon))
    return bf16(bf16(unit) * gamma)


def edited_hidden_delta(hidden, down_input, weights):
    combined = np.zeros(hidden.shape, dtype=np.float64)
    for side, unit in UNITS.items():
        patch = weights[side]
        edited = activation(hidden, patch["gate_proj"][1], patch["up_proj"][1])
        combined += (edited[..., None].astype(float) * patch["down_proj"][1]
                     - down_input[..., unit, None].astype(float) * patch["down_proj"][0])
    return combined


def wrist_motion(action, velocity, actuator, side):
    indices = slice(0, 6) if side == "left" else slice(7, 13)
    target = action + actuator["dt"] * actuator["scale"] * velocity.sum(axis=0)
    arm = actuator["arms"][side]
    return 1000 * np.asarray([
        (arm.forward(modified[indices])[0] @ arm.tcp_offset)[:3, 3]
        - (arm.forward(original[indices])[0] @ arm.tcp_offset)[:3, 3]
        for original, modified in zip(action, target)
    ])


def measure_case(row, data, keys, weights, actuator, states):
    early = min(EARLY, row["episode_steps"] - row["timestep"])
    require(early > 0, "The archived query did not execute any action")
    hidden = data[keys["gate_input"]][:, :early]
    down = data[keys["down_input"]][:, :early]
    x = data[keys["final_norm_input"]][:, :early]
    original_readout = data[keys["readout_input"]][:, :early]
    native_velocity = data["normalized_velocity"][:, :early]
    action = data["action"][:early].astype(np.float64)
    require(hidden.shape == x.shape == original_readout.shape == (10, early, HIDDEN)
            and down.shape == (10, early, 2752) and native_velocity.shape == (10, early, 14),
            "Original final-layer hook or velocity layout differs")
    w0, w1, bias = states
    gamma, eps = actuator["gamma"].astype(np.float32), actuator["epsilon"]
    direction = edited_hidden_delta(hidden, down, weights)
    base_norm = norm_bf16(x, gamma, eps)
    treated_norm = norm_bf16(bf16(x + direction), gamma, eps)
    d_norm = treated_norm.astype(float) - base_norm.astype(float)
    anchor = original_readout.astype(float)
    d_readout = w1 - w0
    bell = d_norm @ w0.T
    clock = anchor @ d_readout.T
    coupling = d_norm @ d_readout.T
    scale = rms(bell) + rms(clock)
    full = bell + clock + coupling
    without_cross = bell + clock
    reconstructed_velocity = bf16(anchor @ w0.T + bias)
    native_rms = rms(native_velocity)
    active = row["arm"]
    other = next(side for side in ("left", "right") if side != active)
    active_bell = wrist_motion(action, bell, actuator, active)
    active_clock = wrist_motion(action, clock, actuator, active)
    active_joint = wrist_motion(action, full, actuator, active)
    no_cross_joint = wrist_motion(action, without_cross, actuator, active)
    inactive_clock = wrist_motion(action, clock, actuator, other)
    return {
        "task": row["task"], "seed": row["scene_seed"], "active_arm": active,
        "original_success": row["official_success"], "query": row["chunk_index"], "early_tokens": early,
        "activation_sha256": row["activation_sha256"],
        "baseline_norm_exact_fraction": float((base_norm == original_readout).mean()),
        "baseline_norm_relative_rms_error": rms(base_norm - original_readout) / rms(original_readout),
        "baseline_velocity_exact_fraction": float((reconstructed_velocity == native_velocity).mean()),
        "baseline_velocity_relative_rms_error": rms(reconstructed_velocity - native_velocity) / native_rms,
        "bell_effect_normalized_velocity_rms": rms(bell),
        "clock_effect_normalized_velocity_rms": rms(clock),
        "bilinear_interaction_normalized_velocity_rms": rms(coupling),
        "interaction_fraction_of_individual_velocity_rms_sum": rms(coupling) / scale if scale else None,
        "active_wrist_bell_mean_z_mm": float(active_bell[:, 2].mean()),
        "active_wrist_clock_mean_z_mm": float(active_clock[:, 2].mean()),
        "active_wrist_clock_max_xyz_mm": float(np.linalg.norm(active_clock, axis=1).max()),
        "inactive_wrist_clock_max_xyz_mm": float(np.linalg.norm(inactive_clock, axis=1).max()),
        "active_wrist_joint_mean_z_mm": float(active_joint[:, 2].mean()),
        "active_wrist_interaction_max_xyz_mm": float(np.linalg.norm(active_joint-no_cross_joint, axis=1).max()),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("bilateral-bundle", "tensor-proof", "clock-bundle", "checkpoint", "norm-stats", "urdf", "output"):
        cli.add_argument("--" + name, required=True, type=Path)
    cli.add_argument("--probe", action="append", required=True, type=Path)
    args = cli.parse_args()
    weights = load_edit(args.bilateral_bundle, read_object(args.tensor_proof))
    actuator = read_actuator(args.checkpoint, args.norm_stats, args.urdf)
    w0, w1, bias, clock = load_clock_projection(args.clock_bundle, args.checkpoint)
    require(np.array_equal(w0, actuator["readout"]), "Inconsistent original actuator readout")
    unique = {}
    for location in args.probe:
        with probe(location) as read:
            manifest = json.loads(read("probe_manifest.json"))
            keys = manifest["raw_signal_keys"]
            require(manifest["original_sha256"] == ORIGINAL and manifest["scope"] in OBSERVED_SCOPES
                    and manifest["device"] == "NVIDIA L4" and manifest["raw_action_token_start"] == 0,
                    "Use observed original same-device activation records")
            for row in manifest["recordings"]:
                identity = tuple(row[k] for k in ("task", "scene_seed", "chunk_index", "activation_sha256"))
                if identity in unique:
                    continue
                packed = read(row["activation_artifact"])
                require(row["saved_actions_exact"] and row["activation_sha256"] == sha(packed),
                        "Observed replay differs from its immutable receipt")
                with np.load(io.BytesIO(packed), allow_pickle=False) as data:
                    unique[identity] = measure_case(row, data, keys, weights, actuator, (w0, w1, bias))
    groups = defaultdict(list)
    for row in unique.values():
        key = (row["task"], row["query"], row["original_success"])
        groups[key].append(row)
    metrics = [
        "bell_effect_normalized_velocity_rms", "clock_effect_normalized_velocity_rms",
        "bilinear_interaction_normalized_velocity_rms", "interaction_fraction_of_individual_velocity_rms_sum",
        "active_wrist_clock_max_xyz_mm", "inactive_wrist_clock_max_xyz_mm",
        "active_wrist_interaction_max_xyz_mm",
    ]
    combined = [
        {"task": task, "query": q, "original_success": success, "observations": len(rows),
         **{f"{name}_median": float(np.median([r[name] for r in rows if r[name] is not None]))
            if any(r[name] is not None for r in rows) else None for name in metrics}}
        for (task, q, success), rows in sorted(groups.items())
    ]
    write_report({
        "schema": "wsp-observed-bell-clock-readout-interaction-v1",
        "scope": "CPU counterfactual on archived original flow states. Local state perturbation with BF16 norm "
                 "and a linear readout. Wrist motion is a fixed-state FK estimate. No edited rollout or score.",
        "official_original_sha256": ORIGINAL, "bell_sha256": CANDIDATE, "clock": clock,
        "distinct_public_observations": len(unique), "groups": combined, "rows": list(unique.values()),
    }, args.output)


if __name__ == "__main__":
    main()
