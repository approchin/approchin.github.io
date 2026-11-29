#!/usr/bin/env python3
"""Compute a BF16 action-readout repair with one direct linear solve on CPU."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase2"))
from weight_edit import bf16_values


ROWS = np.array([8, 9])
TENSOR = "model.action_out_proj.weight"
ORIGINAL_SHA = "12153da33b2712d1e17a35a334596f205bb95b6dcd6ad8725ef5d27d6d968752"
PARENT_SHA = "ef0dd7490c5af70d633cee418fd6df96d80f00e2cab9fb64a949e6bc184d7f74"


def covariance(tasks):
    matrices = []
    for observations in tasks.values():
        values = np.concatenate(observations).astype(np.float64)
        matrices.append(values.T @ values / len(values))
    return np.mean(matrices, axis=0)


def power(weights, metric):
    return max(0.0, float(np.sum((weights @ metric) * weights)))


def make_head(original, difference):
    head = original.copy()
    reference = bf16_values(original[ROWS])
    changed = bf16_values(np.asarray(reference + difference, dtype=np.float32))
    head[ROWS] = np.where(changed != reference, changed, original[ROWS])
    return head


def action_plan(head, original):
    entries = [{"index": [int(row), int(column)], "value": float(head[row, column])}
               for row in ROWS for column in np.flatnonzero(head[row] != original[row])]
    if not entries:
        raise ValueError("No effective BF16 change relative to the original")
    explanation = ("Retain the successful parent's projection on development states for multiple tasks, "
                   "reduce that projection shift on states from the two regressions, and write the calibrated "
                   "rows into a separately materialized original checkpoint.")
    return {"version": 1, "base_sha256": ORIGINAL_SHA, "description": explanation,
            "edits": [{"tensor": TENSOR, "op": "sparse_set", "entries": entries, "reason": explanation}]}


def fit(args):
    rows = json.loads((args.probe / "projection_frames.json").read_text())["frames"]
    with np.load(args.probe / "projection_features.npz", allow_pickle=False) as data:
        values, original, parent = (data[key] for key in ("activations", "original", "parent"))
    if values.shape != (len(rows), 10, 50, 768) or not np.isfinite(values).all():
        raise ValueError("The fixed-input action-head activations are incomplete")
    directions = bf16_values(parent[ROWS]).astype(np.float64) - bf16_values(original[ROWS]).astype(np.float64)
    if tuple(np.flatnonzero(np.any(parent != original, axis=1))) != tuple(ROWS) or not np.any(directions):
        raise ValueError("The inputs do not contain the expected BF16 action head edit")

    groups = {"keep": defaultdict(list), "regression": defaultdict(list)}
    assessments = defaultdict(list)
    for row, activation in zip(rows, values, strict=True):
        span = row["valid_tokens"]
        if not 1 <= span <= 50:
            raise ValueError("Invalid number of executed action tokens")
        matrix = activation[:, :span, :].reshape(-1, 768)
        evaluations = "fit" if row["fit"] else "reserved"
        assessments[(row["task"], row["role"], evaluations)].append(matrix)
        if row["fit"]:
            groups[row["role"]][row["task"]].append(matrix)
    if len(groups["keep"]) < 3 or len(groups["regression"]) != 2:
        raise ValueError("A joint repair needs both regressions and multiple successful tasks")

    keep, repair = (covariance(groups[name]) for name in ("keep", "regression"))
    ridge = args.ridge_fraction * np.trace(keep + repair) / keep.shape[0]
    protected = keep + ridge * np.eye(keep.shape[0])
    update = np.linalg.solve(protected + args.regression_weight * repair, protected @ directions.T).T
    candidate = make_head(original, update)
    effective = bf16_values(candidate[ROWS]).astype(np.float64) - bf16_values(original[ROWS]).astype(np.float64)
    reference_energy = power(directions, keep)
    if reference_energy <= 0 or not np.any(effective):
        raise ValueError("The fitted edit has no measured action-head effect")

    # Calibrate uniform attenuation to the repair's same fit-set preservation error.
    kept_error = power(effective - directions, keep)
    uniform_scale = float(np.clip(1.0 - np.sqrt(kept_error / reference_energy), 0.0, 1.0))
    uniform = make_head(original, directions * uniform_scale)
    uniform_effective = bf16_values(uniform[ROWS]).astype(np.float64) - bf16_values(original[ROWS]).astype(np.float64)

    evaluations = []
    for (task, role, scope), observations in assessments.items():
        metric = covariance({task: observations})
        target = directions if role in ("keep", "check") else np.zeros_like(directions)
        measurements = {label: np.sqrt(power(weight - target, metric) / len(ROWS))
                        for label, weight in [("original", np.zeros_like(directions)), ("parent", directions),
                                              ("repair", effective), ("uniform", uniform_effective)]}
        evaluations.append({"task": task, "role": role, "scope": scope, "frames": len(observations),
                            "normalized_velocity_rms_from_owner": measurements})

    args.output.mkdir(parents=True, exist_ok=True)
    np.savez(args.output / "heads.npz", repair=candidate, uniform=uniform)
    (args.output / "repair_plan.json").write_text(json.dumps(action_plan(candidate, original), indent=2) + "\n")
    result = {"original_sha256": ORIGINAL_SHA, "parent_sha256": PARENT_SHA, "action_head_rows": ROWS.tolist(),
              "regression_weight": args.regression_weight, "ridge_fraction": args.ridge_fraction,
              "ridge": float(ridge), "uniform_scale": uniform_scale,
              "bf16_changed_elements": int(np.count_nonzero(effective)),
              "bf16_delta_l2": float(np.linalg.norm(effective)), "frames": rows,
              "fit_tasks": {key: sorted(tasks) for key, tasks in groups.items()}, "estimates": evaluations}
    (args.output / "projection_fit.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: result[key] for key in ("bf16_changed_elements", "bf16_delta_l2", "fit_tasks")}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--regression-weight", type=float, default=1.0)
    parser.add_argument("--ridge-fraction", type=float, default=0.02)
    args = parser.parse_args()
    if not (0 < args.regression_weight <= 4 and 0 < args.ridge_fraction <= 1):
        parser.error("Use finite, positive projection weights")
    fit(args)
