#!/usr/bin/env python3
"""Compile a protected alarm-clock readout from several button-height paths."""

import argparse
import json
from pathlib import Path

import numpy as np

import collect_alarmclock_paired_original as capture
import compile_alarmclock_protected_repair as protected
import compile_alarmclock_q1_donor_path as donor_path
import compile_alarmclock_q1_readout as readout


FILES = ("atlas.json", "trajectory.jsonl", "physics.jsonl.gz")


def native_cases(probe, references):
    hidden, hashes = protected.full_capture(probe)
    result = {}
    for (seed, query), (states, proof) in hidden.items():
        shot = references[readout.TASK, seed, query]
        readout.original.check(proof["snapshot_sha256"] == readout.original.digest(shot.path),
                              f"Native features and same-device rollout differ for {seed}/{query}")
        archive = probe / f"{readout.TASK}_{seed}_q{query}.npz"
        with np.load(archive, allow_pickle=False) as wire:
            action = wire["action"][:, :6].astype(float)
        result[seed, query] = (readout.original.DT * states.sum(axis=0), action, {
            "asset": proof["asset"], "success": shot.episode["official_success"],
            "initial_flow_noise_sha256": proof["noise_sha256"],
            "executed_tokens": proof["executed_commands_original"],
        })
    return result, hashes


def geometry_for(cases, references):
    def inputs(_):
        for seed, query in cases:
            if query != 1:
                continue
            record = references[readout.TASK, seed, query]
            root = record.path.parent.parent
            yield root, {name: (root / name).read_bytes() for name in FILES}, record.episode

    return donor_path.paths(None, cases, frames=50, inputs=inputs)


def fit_paths(cases, goals, native, limit, excluded=()):
    x_rows, y_rows = [], []
    selected = [key for key in cases if key[0] not in excluded]
    early = sum(q == 0 for _, q in selected)
    controls = sum(q == 1 and s not in goals for s, q in selected)
    targets = sum(q == 1 and s in goals for s, q in selected)
    for seed, query in selected:
        x = cases[seed, query][0]
        if query == 1 and seed in goals:
            y, end = goals[seed]
            x, y = x[:end+1], y[:end+1]
            scale = np.sqrt((3. / targets) * np.r_[.5, np.full(end, .5 / end)])[:, None]
        else:
            y = np.zeros((len(x), 6))
            scale = np.sqrt(1. / (len(x) * (early if query == 0 else controls)))
        x_rows.append(x * scale)
        y_rows.append(y * scale)
    X, Y = np.concatenate(x_rows), np.concatenate(y_rows)
    return protected.bounded_projection(X.T @ X, Y.T @ X, native, limit)


def height_error(cases, geometry, goals, arm, scales, change, failed, normal):
    _, end = goals[failed]
    before, after = heights(cases[failed, 1], geometry[failed], arm, scales, change, end+1)
    target = geometry[normal]["z"][1:end+1]
    before_mae = np.mean(np.abs(before[1:] - target))
    after_mae = np.mean(np.abs(after[1:] - target))
    controls = [heights(cases[normal, q], geometry[normal], arm, scales, change,
                       cases[normal, q][2]["executed_tokens"]) for q in (0, 1)]
    return {"failed": failed, "normal": normal, "target_executed_tokens": end,
            "donor_path_mae_before_mm": float(before_mae), "donor_path_mae_after_mm": float(after_mae),
            "normal_q0_q1_max_abs_z_shift_mm": [float(np.max(np.abs(y-x))) for x,y in controls]}


def heights(case, geometry, arm, scales, change, count):
    x, commands, _ = case
    base = commands[:count]
    edited = base + (x[:count] @ change.T) * scales
    z0 = geometry["center"][2]
    return tuple(np.asarray([1000*((arm.forward(q)[0] @ arm.tcp_offset)[2, 3] - z0) for q in qs])
                 for qs in (base, edited))


def compile_plan(args):
    out = args.output.resolve()
    readout.original.check(not out.exists(), "Choose a new output folder for the weight edit")
    readout.original.check(readout.original.digest(args.stats) == readout.original.STATS,
                          "The action normalization is not from the original deployment")
    evidence, references = capture.replay_inputs(args.same_device_original, args.historical_development)
    cases, probe_hashes = native_cases(args.probe, references)
    geometry = geometry_for(cases, references)
    stats = readout.original.read(args.stats)["norm_stats"]["action.arm.position"]
    scales = ((np.asarray(stats["q99"]) - np.asarray(stats["q01"]) + 1e-6) / 2)[readout.LEFT]
    arm = readout.arms_from_urdf(args.urdf)["left"]
    goals, paths = donor_path.goals_for_pairs(cases, geometry, arm, readout.left_limits(args.urdf), scales)
    native = readout.original.bf(readout.read_head(args.checkpoint.resolve(), args.phase2_dir)).astype(float)
    parent, parent_identity = protected.parent_change(args.v4_plan, native)
    limit = np.linalg.norm(parent)
    transfer = []
    for failed, normal in readout.PAIRS:
        estimate, _ = fit_paths(cases, goals, native, limit, (failed, normal))
        transfer.append(height_error(cases, geometry, goals, arm, scales, estimate, failed, normal))
    change, solve = fit_paths(cases, goals, native, limit)
    rows, columns = np.nonzero(change)
    entries = [{"index": [int(readout.LEFT[i]), int(j)], "value": float(native[i, j] + change[i, j])}
               for i, j in zip(rows, columns)]
    plan = {"version": 1, "base_sha256": readout.original.BASE,
            "description": "Multiscene alarm-clock approach with full-Q0 and successful-Q1 protection.",
            "edits": [{"tensor": readout.HEAD, "op": "sparse_set", "entries": entries,
                       "reason": "Fit button-relative successful approaches through first contact on three development pairs."}]}
    out.mkdir(parents=True)
    readout.original.publish(out / "edit_plan.json", plan)
    report = {"schema": "wsp-alarmclock-multiscene-height-readout-v1", "compiled_only": True,
              "source_gpu_uuid": evidence["gpu_uuid"], "probe_sha256": probe_hashes, **parent_identity,
              "plan_sha256": readout.original.digest(out / "edit_plan.json"), "solve": solve,
              "leave_one_pair_out": transfer, "target_paths": paths,
              "scope": "Development. Frozen features estimate command changes. Official closed-loop evaluation measures contact and success."}
    readout.original.publish(out / "design_receipt.json", report)
    print(json.dumps({"plan_sha256": report["plan_sha256"], "leave_one_pair_out": transfer}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("probe", "same-device-original", "historical-development", "stats", "urdf", "checkpoint", "v4-plan", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--phase2-dir", type=Path, default=Path(__file__).resolve().parents[1] / "phase2")
    compile_plan(parser.parse_args())
