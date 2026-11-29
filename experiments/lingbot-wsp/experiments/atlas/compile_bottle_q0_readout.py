#!/usr/bin/env python3
"""Compile one rank-one left-arm readout pilot from original Q0 inputs on CPU."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from compile_bottle_q0_phase_gate import digest_array
from measure_alarmclock import arms_from_urdf
from replay_bottle_precontact_geometry import envelope, left_limits, shift_tcp
import write_bottle_q0_candidate as original


HEAD = "model.action_out_proj.weight"
LEFT = np.array([0, 1, 2, 3, 4, 5])
SEEDS = (original.TARGET, *original.PROTECT)
START, STOP = 40, 47
PEAK_MM = -4.0
RIDGE_FRACTION = 1e-6
BASE_HEADER = "28d77cdc7c680358eb5bd943c5d3a70dd269760b2fdedbffdbb159b5267bf974"
BASE_BYTES = 16789932052


def native_cases(probe):
    manifest = original.read(probe / "probe_manifest.json")
    original.check(
        manifest["original_sha256"] == original.BASE and manifest["lingbot_git"] == original.REV
        and manifest["raw_action_token_start"] == 0 and manifest["raw_action_token_stop_exclusive"] == 50
        and manifest["raw_source_state_token_counts"]["readout_input"] == 0,
        "Expected an original Q0 full50 action-head capture with no state token in the head input",
    )
    cases = {}
    for seed in SEEDS:
        rows = [r for r in manifest["recordings"] if (r["task"], r["scene_seed"], r["chunk_index"])
                == (original.TASK, seed, 0)]
        original.check(len(rows) == 1, f"Expected one Q0 record for {seed}")
        row = rows[0]
        original.check(
            row["timestep"] == 0 and row["saved_actions_exact"] and row["official_success"] == (seed != original.TARGET)
            and row["asset_pair"] == ["001_bottle/base13", "001_bottle/base16"],
            f"Incorrect native Q0 provenance for {seed}",
        )
        path = probe / row["activation_artifact"]
        original.check(path.parent == probe and original.digest(path) == row["activation_sha256"],
                       f"Activation digest differs for {seed}")
        with np.load(path, allow_pickle=False) as trace:
            hidden = trace[manifest["raw_signal_keys"]["readout_input"]]
            action = trace["action"]
            noise = trace["initial_flow_noise_bytes"]
            original.check(
                hidden.shape == (10, 50, 768) and action.shape == (50, 14) and action.dtype == np.float32
                and np.isfinite(hidden).all() and np.isfinite(action).all()
                and np.array_equal(trace["raw_action_token_indices"], np.arange(50))
                and digest_array(action) == row["full_returned_action_f32_sha256"]
                and noise.dtype == np.uint8 and noise.nbytes == 7500
                and digest_array(noise) == row["initial_flow_noise_sha256"],
                f"Original readout, commands, token indices or BF16 initial noise differ for {seed}",
            )
            features = original.DT * hidden.sum(axis=0, dtype=np.float64)
        cases[seed] = (features, action, {k: row[k] for k in (
            "activation_sha256", "full_returned_action_f32_sha256", "initial_flow_noise_sha256", "input_sha256")})
    return cases


def read_head(directory, phase2):
    sys.path.insert(0, str(phase2.resolve()))
    import weight_edit

    original.check(Path(weight_edit.__file__).resolve().parent == phase2.resolve(), "Unexpected checkpoint parser")
    source = weight_edit.checkpoint(directory)
    tensor = source.tensors[HEAD]
    original.check(source.header_sha256 == BASE_HEADER and source.size == BASE_BYTES and tensor.shape == (75, 768),
                   "Unexpected F32 original checkpoint size, header or action-head shape")
    for name, expected in original.CONFIGS.items():
        original.check(original.digest(directory / name) == expected, f"Unexpected original {name}")
    matrix = np.memmap(source.model, mode="r", dtype="<f4", offset=tensor.start, shape=tensor.shape)
    return matrix[LEFT].copy()


def response(action, arm, limits, scales):
    goal = np.zeros((50, 6))
    for token, amplitude in enumerate(envelope(STOP - START), START):
        q = action[token, :6].astype(float)
        target, _, _ = shift_tcp(arm, limits, q, PEAK_MM * amplitude / 1000.)
        goal[token] = (target.astype(float) - q) / scales
    return goal


def rank_one_ridge(features, goals):
    """Exact rank <=1 ridge solution. The right singular direction is solved analytically."""
    gram = features @ features.T
    top = float(np.linalg.eigvalsh(gram)[-1])
    original.check(np.isfinite(top) and top > 0., "Zero or invalid original readout design")
    lam = top * RIDGE_FRACTION
    coeff = np.linalg.solve(gram + lam * np.eye(len(gram)), goals)
    full = features.T @ coeff
    fitted_energy = goals.T @ (gram @ coeff)
    eig, basis = np.linalg.eigh((fitted_energy + fitted_energy.T) / 2)
    direction = basis[:, -1]
    delta = np.outer(direction, full @ direction)
    original.check(np.isfinite(delta).all() and eig[-1] > 0., "No available rank-one readout response")
    return delta, {"ridge": lam, "relative_ridge": RIDGE_FRACTION,
                   "top_rank_one_fraction_of_fitted_energy": float(eig[-1] / np.maximum(eig, 0.).sum())}


def direct_measurement(features, action, delta, scales, arm):
    joint_delta = (features @ delta.T) * scales
    xyz = []
    for q, dq in zip(action[:, :6].astype(float), joint_delta, strict=True):
        old = arm.forward(q)[0] @ arm.tcp_offset
        new = arm.forward(q + dq)[0] @ arm.tcp_offset
        xyz.append(1000 * old[:3, :3].T @ (new[:3, 3] - old[:3, 3]))
    xyz = np.asarray(xyz)
    size = np.linalg.norm(xyz, axis=1)
    return {"t0_left_local_xyz_mm": xyz[0].tolist(), "early_0_39_max_left_tcp_mm": float(size[:START].max()),
            "late_40_46_left_local_y_mm": xyz[START:STOP, 1].tolist(),
            "tail_47_49_max_left_tcp_mm": float(size[STOP:].max()), "all50_max_left_tcp_mm": float(size.max())}


def compile_plan(args):
    output, base, probe = (p.resolve() for p in (args.output, args.checkpoint, args.probe))
    for source in (base, probe):
        original.check(source != output and not output.is_relative_to(source) and not source.is_relative_to(output),
                       "Keep plan output separate from its sources")
    original.check(original.digest(args.stats) == original.STATS, "Unexpected original normalization statistics")
    orig_head = read_head(base, args.phase2_dir)
    stats = original.read(args.stats)["norm_stats"]["action.arm.position"]
    scales = ((np.asarray(stats["q99"]) - np.asarray(stats["q01"]) + 1e-6) / 2)[LEFT]
    original.check(np.isfinite(scales).all() and (scales > 0.).all(), "Invalid left-arm normalization")
    arm = arms_from_urdf(args.urdf)["left"]
    cases = native_cases(probe)
    X, Y = [], []
    for seed, (features, action, _) in cases.items():
        if seed == original.TARGET:
            goal = response(action, arm, left_limits(args.urdf), scales)
            weights = np.r_[np.full(START, 1/START), np.full(STOP-START, 1/(STOP-START)),
                            np.full(50-STOP, 1/(50-STOP))]
        else:
            goal = np.zeros((50, 6))
            weights = np.full(50, 1/50)
        X.append(features * np.sqrt(weights[:, None]))
        Y.append(goal * np.sqrt(weights[:, None]))
    delta, solution = rank_one_ridge(np.concatenate(X), np.concatenate(Y))
    native = original.bf(orig_head).astype(float)
    replacement = original.bf(native + delta)
    effective = replacement.astype(float) - native
    rows, cols = np.nonzero(effective)
    original.check(len(rows) > 0, "The rank-one update rounded to zero in native BF16")
    entries = [{"index": [int(LEFT[i]), int(j)], "value": float(replacement[i, j])} for i, j in zip(rows, cols)]
    plan = {"version": 1, "base_sha256": original.BASE, "description": "Q0 bottle V3 rank-one left-arm action readout.",
            "edits": [{"tensor": HEAD, "op": "sparse_set", "entries": entries,
                       "reason": "BF16-effective coordinates of the closed-form left-arm readout correction."}]}
    output.mkdir(parents=True, exist_ok=True)
    original.publish(output / "edit_plan.json", plan)
    receipt = {
        "schema": "wsp-bottle-q0-rank-one-readout-v3", "original_sha256": original.BASE,
        "plan_sha256": original.digest(output / "edit_plan.json"), "compiler_sha256": original.digest(Path(__file__)),
        "probe_manifest_sha256": original.digest(probe / "probe_manifest.json"), "stats_sha256": original.STATS,
        "urdf_sha256": original.digest(args.urdf), "original_six_f32_rows_sha256": digest_array(orig_head),
        "inputs": {str(s): evidence for s, (_, _, evidence) in cases.items()},
        "target_seed": original.TARGET, "protection_seeds": original.PROTECT, "target_tokens_half_open": [START, STOP],
        "target_peak_local_hand_y_mm": PEAK_MM, "head_rows_left_six": LEFT.tolist(),
        "unchanged_rows_right_arm": [6,7,8,9,10,11], "unchanged_rows_left_right_gripper": [14,15],
        "flow_dt_bf16": original.DT, "group_weight": "One each for target 0..39, 40..46, 47..49 and each full normal scene.",
        "solve": solution, "rank_before_rounding": 1, "rank_after_coordinate_bf16_rounding": int(np.linalg.matrix_rank(effective)),
        "bf16_changed_entries": len(entries), "compiled_only": True, "weight_files_created": 0,
        "direct_frozen_readout": {str(s): direct_measurement(x, q, effective, scales, arm)
                                  for s, (x, q, _) in cases.items()},
        "scope": "Direct predictions hold all ten native hidden states fixed. Euler feedback and BF16 output accumulation can change all action coordinates during real replay. Materialization verifies the full original SHA.",
    }
    original.publish(output / "design_receipt.json", receipt)
    print(json.dumps({"plan_sha256": receipt["plan_sha256"], "bf16_changed_entries": len(entries)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan-only", action="store_true", required=True)
    for name in ("probe", "checkpoint", "stats", "urdf", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--phase2-dir", type=Path, default=Path(__file__).resolve().parents[1] / "phase2")
    compile_plan(parser.parse_args())


if __name__ == "__main__":
    main()
