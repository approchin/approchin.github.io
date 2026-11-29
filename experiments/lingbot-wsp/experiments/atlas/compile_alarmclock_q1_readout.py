#!/usr/bin/env python3
"""Plan a static left-arm Q1 readout intervention from the pinned alarm-clock Development capture."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile

import numpy as np

from compile_bottle_q0_readout import HEAD, LEFT, RIDGE_FRACTION, read_head
from hammer_kinematics import rotation_error
from measure_alarmclock import arms_from_urdf
from replay_bottle_precontact_geometry import COMMAND_LIMITS, left_limits, orientation_residual
import write_bottle_q0_candidate as original


TASK = "click_alarmclock"
PAIRS = ((3300028, 3300001), (3300014, 3300013), (3300037, 3300032))
EARLY = (3300001, 3300013, 3300014, 3300024, 3300027)
TARGET = (5, 6)
MANIFEST = "821cac69582a1388ab2923c31bfc1fc3cb044dad4dbd7f59ed02c3d1d9fa73b1"
AUDIT = "30b984c1f21142be0cf5c56fd3835c6d4f04bdeefba5c2f34a4d9d787e75b724"
HEAD_SLICE = "6e6b55131bd5ad4b35b75fc79577a3e8462f45def72fc2fc4bddacd6457cc3b8"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def captures(source):
    keys = [(seed, 1) for pair in PAIRS for seed in pair] + [(seed, 0) for seed in EARLY]
    names = {key: f"{TASK}_{key[0]}_q{key[1]}.npz" for key in keys}
    wanted = {"probe_manifest.json", "input_audit.json", *names.values()}
    if source.is_dir():
        root = source if (source / "probe_manifest.json").is_file() else source / "expert_probe"
        raw = {name: (root / name).read_bytes() for name in wanted}
    else:
        raw = {}
        with tarfile.open(source, "r|*") as archive:
            for member in archive:
                name = member.name.removeprefix("expert_probe/")
                if member.isfile() and member.name == "expert_probe/" + name and name in wanted:
                    original.check(name not in raw, f"Ambiguous archive member {name}")
                    raw[name] = archive.extractfile(member).read()
    original.check(set(raw) == wanted and sha(raw["probe_manifest.json"]) == MANIFEST
                   and sha(raw["input_audit.json"]) == AUDIT, "Expected the registered Development 32 activation archive")
    manifest = json.loads(raw["probe_manifest.json"])
    audit = json.loads(raw["input_audit.json"])
    original.check(manifest["original_sha256"] == audit["base_sha256"] == original.BASE
                   and manifest["lingbot_git"] == original.REV and manifest["terminal_action_tokens"] == 10
                   and audit["run_seed"] == 32, "Incorrect original policy or development capture")
    records = {(r["scene_seed"], r["chunk_index"]): r for r in manifest["recordings"] if r["task"] == TASK}
    verified = {(e["actual_seed"], q["chunk_index"]): q for e in audit["episodes"] if e["task"] == TASK
                for q in e["queries"]}
    result = {}
    for key, name in names.items():
        seed, query = key
        row, proof = records[key], verified[key]
        original.check(row["timestep"] == proof["timestep"] == 50 * query and row["saved_actions_exact"]
                       and row["arm"] == "left" and row["activation_artifact"] == name
                       and sha(raw[name]) == row["activation_sha256"] and row["input_sha256"] == proof["input_sha256"]
                       and row["initial_flow_noise_sha256"] == proof["noise_sha256"]
                       and row["snapshot_sha256"] == proof["snapshot_sha256"], f"Native provenance differs for {key}")
        with np.load(io.BytesIO(raw.pop(name)), allow_pickle=False) as trace:
            action, hidden = trace["action"], trace["readout_input"]
            original.check(action.shape == (50, 14) and action.dtype == np.float32
                           and hidden.shape == (10, 10, 768) and np.isfinite(action).all() and np.isfinite(hidden).all(),
                           f"Unexpected native action-head inputs for {key}")
            features = original.DT * np.sum(hidden, axis=0, dtype=np.float64)
        result[key] = (features, action[:10, :6].astype(float), {
            "executed_among_first10": min(10, proof["executed_commands"]), "asset": row["asset"],
            "success": row["official_success"], "gripper_at_query": row["gripper_at_query"],
            "activation_sha256": row["activation_sha256"], "initial_flow_noise_sha256": proof["noise_sha256"],
            "snapshot_sha256": proof["snapshot_sha256"], "native_action_f32_sha256": sha(action.tobytes())})
    for failed, normal in PAIRS:
        f, n = result[failed, 1][2], result[normal, 1][2]
        original.check(not f["success"] and n["success"] and f["asset"] == n["asset"]
                       and min(f["executed_among_first10"], n["executed_among_first10"]) > max(TARGET),
                       "Q1 pair is unmatched or actions 55 and 56 were censored")
    return result


def world_z_ik(arm, limits, q, shift_mm):
    return world_xyz_ik(arm, limits, q, np.array([0., 0., shift_mm]))


def world_xyz_ik(arm, limits, q, shift_mm):
    pose = arm.forward(q)[0] @ arm.tcp_offset
    shift_mm = np.asarray(shift_mm, dtype=float)
    length = np.linalg.norm(shift_mm)
    if length == 0.:
        return q.copy()
    direction = shift_mm/length
    goal = pose[:3, 3] + shift_mm / 1000.
    trial = q.copy()
    for _ in range(6):
        link, origins, axes = arm.forward(trial)
        now = link @ arm.tcp_offset
        jac = np.vstack((np.cross(axes, now[:3, 3] - origins).T, 0.1 * axes.T))
        rhs = np.r_[goal - now[:3, 3], 0.1 * orientation_residual(pose[:3, :3], now[:3, :3])]
        trial += np.linalg.solve(jac.T @ jac + 1e-6 * np.eye(6), jac.T @ rhs)
    wire = trial.astype(np.float32).astype(float)
    actual = arm.forward(wire)[0] @ arm.tcp_offset
    delta = 1000 * (actual[:3, 3] - pose[:3, 3])
    angle = np.rad2deg(rotation_error(actual[:3, :3], pose[:3, :3]))
    along = float(delta @ direction)
    original.check(np.all((wire >= limits[:, 0]) & (wire <= limits[:, 1]))
                   and abs(along - length) <= COMMAND_LIMITS["absolute_axis_error_mm"]
                   and np.linalg.norm(delta-along*direction) <= COMMAND_LIMITS["transverse_mm"]
                   and angle <= COMMAND_LIMITS["orientation_error_deg"], "World translation target failed pinned FK/limits")
    return wire


def solve(cases, arm, limits, shift_mm, scales):
    designs, goals = [], []
    for (seed, query), (features, action, _) in cases.items():
        goal = np.zeros((10, 6))
        weights = np.full(10, 0.1)
        if query == 1 and seed in {p[0] for p in PAIRS}:
            for t in TARGET:
                goal[t] = (world_z_ik(arm, limits, action[t], shift_mm) - action[t]) / scales
            # Within each failed query, equal total weight for token 0, tokens 5/6 and the seven others.
            weights[:] = 1 / 21
            weights[0] = 1 / 3
            weights[list(TARGET)] = 1 / 6
        designs.append(features * np.sqrt(weights[:, None]))
        goals.append(goal * np.sqrt(weights[:, None]))
    X, Y = np.concatenate(designs), np.concatenate(goals)
    gram = np.einsum("ih,jh->ij", X, X, optimize=False)
    ridge = float(np.linalg.eigvalsh(gram)[-1]) * RIDGE_FRACTION
    original.check(np.isfinite(ridge) and ridge > 0., "Degenerate original readout features")
    coefficients = np.linalg.solve(gram + ridge * np.eye(len(gram)), Y)
    delta = np.einsum("ih,ik->kh", X, coefficients, optimize=False)
    original.check(np.isfinite(delta).all(), "Invalid joint readout solution")
    return delta, ridge


def fixed_measurement(case, effective, scales, arm):
    x, native, _ = case
    dq = np.einsum("th,kh->tk", x, effective, optimize=False) * scales
    before = np.stack([arm.forward(q)[0] @ arm.tcp_offset for q in native])
    after = np.stack([arm.forward(q)[0] @ arm.tcp_offset for q in native + dq])
    delta = 1000 * (after[:, :3, 3] - before[:, :3, 3])
    z = before[:, 2, 3] * 1000
    return {"native_z_tokens5_6_mean_minus_token0_mm": float(z[list(TARGET)].mean() - z[0]),
            "direct_delta_world_z_at_5_6_mm": delta[list(TARGET), 2].tolist(),
            "direct_shift_in_late_minus_first_z_mm": float(delta[list(TARGET), 2].mean() - delta[0, 2]),
            "first_delta_xyz_mm": delta[0].tolist(), "max10_delta_xyz_norm_mm": float(np.linalg.norm(delta, axis=1).max()),
            "max10_lateral_xy_mm": float(np.linalg.norm(delta[:, :2], axis=1).max()),
            "max10_rotation_deg": float(max(np.rad2deg(rotation_error(a[:3, :3], b[:3, :3])) for a, b in zip(before, after)))}


def run(args):
    original.check(np.isfinite(args.shift_mm) and args.shift_mm < 0, "Choose a finite negative world-Z shift in mm")
    output = args.output.resolve()
    for source in (args.probe, args.checkpoint, args.native_head_slice):
        if source is not None:
            parent = source.resolve()
            original.check(output != parent and not output.is_relative_to(parent) and not parent.is_relative_to(output),
                           "Plan output must be separate from all input paths")
    original.check(original.digest(args.stats) == original.STATS, "Incorrect action normalization")
    stats = original.read(args.stats)["norm_stats"]["action.arm.position"]
    scales = ((np.asarray(stats["q99"]) - np.asarray(stats["q01"]) + 1e-6) / 2)[LEFT]
    if args.checkpoint:
        native = original.bf(read_head(args.checkpoint.resolve(), args.phase2_dir)).astype(float)
    else:
        original.check(original.digest(args.native_head_slice) == HEAD_SLICE, "Expected verified original BF16 rows 0..5")
        with np.load(args.native_head_slice, allow_pickle=False) as snap:
            native = snap["out_weight"].astype(float)
        original.check(native.shape == (6, 768) and np.array_equal(native, original.bf(native)), "Invalid original head slice")
    arm = arms_from_urdf(args.urdf)["left"]
    cases = captures(args.probe)
    delta, ridge = solve(cases, arm, left_limits(args.urdf), args.shift_mm, scales)
    replacement = original.bf(native + delta)
    effective = replacement.astype(float) - native
    rows, cols = np.nonzero(effective)
    original.check(len(rows) > 0, "No changed native BF16 left-arm weights")
    entries = [{"index": [int(LEFT[i]), int(j)], "value": float(replacement[i, j])} for i, j in zip(rows, cols)]
    plan = {"version": 1, "base_sha256": original.BASE, "description": "Alarm-clock Q1 static left-arm readout calibration.",
            "edits": [{"tensor": HEAD, "op": "sparse_set", "entries": entries,
                       "reason": "One closed-form six-output world-Z calibration with original Q0 and Q1 protections."}]}
    output.mkdir(parents=True, exist_ok=True)
    original.publish(output / "edit_plan.json", plan)
    report = {"schema": "wsp-alarmclock-q1-world-z-readout-v1", "original_sha256": original.BASE, "compiled_only": True,
              "plan_sha256": original.digest(output / "edit_plan.json"), "compiler_sha256": original.digest(Path(__file__)),
              "urdf_sha256": original.digest(args.urdf), "stats_sha256": original.STATS, "original_bf16_head_sha256": sha(native.astype("<f4").tobytes()),
              "probe_manifest_sha256": MANIFEST, "native_audit_sha256": AUDIT, "pairs_failed_normal": PAIRS,
              "protect_early_q0": EARLY, "requested_shift_mm": args.shift_mm, "q1_world_z_target_absolute_actions": [55,56],
              "ridge": ridge, "relative_ridge": RIDGE_FRACTION, "continuous_rank": int(np.linalg.matrix_rank(delta)),
              "effective_rank_bf16": int(np.linalg.matrix_rank(effective)), "changed_bf16_entries": len(entries),
              "edited_head_rows": LEFT.tolist(), "n_unique_scenes": len({key[0] for key in cases}), "n_queries": len(cases),
              "case_measurements": {f"{s}_q{q}": {**c[2], **fixed_measurement(c, effective, scales, arm)}
                                    for (s, q), c in cases.items()},
              "scope": "Original inputs and noise hashes cross-checked with native capture audit. All ten returned tokens are protected in control queries, including unexecuted success tails. Frozen hidden-path estimates omit Euler feedback and output rounding. Paired scenes have distinct native observations. Only left joint rows are directly touched."}
    original.publish(output / "design_receipt.json", report)
    print(json.dumps({k: report[k] for k in ("plan_sha256", "requested_shift_mm", "changed_bf16_entries")}), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan-only", required=True, action="store_true")
    p.add_argument("--probe", type=Path, required=True, help="Original .tgz or its expert_probe directory")
    weights = p.add_mutually_exclusive_group(required=True)
    weights.add_argument("--checkpoint", type=Path)
    weights.add_argument("--native-head-slice", type=Path, help="Pinned native BF16 left-arm slice as a CPU alternative")
    for name in ("stats", "urdf", "output"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--shift-mm", type=float, default=-15.)
    p.add_argument("--phase2-dir", type=Path, default=Path(__file__).resolve().parents[1] / "phase2")
    run(p.parse_args())


if __name__ == "__main__":
    main()
