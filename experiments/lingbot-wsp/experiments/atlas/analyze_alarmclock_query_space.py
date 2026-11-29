#!/usr/bin/env python3
"""Measure whether a static rank-one query gate can separate observed actions."""

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import tarfile

import numpy as np

from summarize import require, write_report


DISCOVERY_SEED = 3300014
VALIDATION_SEED = 3300037
REFERENCE_SEED = 3300013
GUARD_Q1 = {3300013, 3300029, 3300033, 3300027}
GUARD_Q0 = {3300014, 3300018, 3300006}
RELATIVE_CUTOFF = 1e-3


def load_archive(path):
    traces = []
    with tarfile.open(path) as bundle:
        names = {m.name.removeprefix("./"): m for m in bundle if m.isfile()}
        header = next(n for n in names if n.endswith("/query_probe_result.json"))
        report = json.load(bundle.extractfile(names[header]))
        require(report["schema"] == "wsp-alarmclock-action-query-timing-v1" and len(report["q_inputs"]) == 18,
                "Expected the complete observed native-Q trace receipt")
        prefix = header.rsplit("/", 1)[0]
        for row in report["q_inputs"]:
            raw = bundle.extractfile(names[f"{prefix}/{row['archive']}"]).read()
            require(hashlib.sha256(raw).hexdigest() == row["sha256"], "Q-input archive changed")
            with np.load(BytesIO(raw), allow_pickle=False) as f:
                traces.append((row, {k: v.astype(np.float64) for k, v in f.items()}))
    return report, traces


def active_commands(row):
    count = row["shared_executed_commands"]
    return (5, 6) if count == 6 else (6, 7, 8, 9)


def split_h(row, x):
    eligible = list(range(row["shared_executed_commands"] + 1))
    actions = active_commands(row) if row["kind"] == "rising_q1" else ()
    protected = [i for i in eligible if i not in actions]
    return x[:, actions].reshape(-1, x.shape[-1]), x[:, protected].reshape(-1, x.shape[-1])


def project(direction, basis):
    coefficients = np.sum(basis * direction, axis=1)
    return direction - np.sum(coefficients[:, None] * basis, axis=0)


def analyze(report, traces):
    results = []
    for layer in report["layer_indices"]:
        training_protected, primary_target, primary_reference, independent = [], [], [], []
        for row, arrays in traces:
            x = arrays[f"layer_{layer}"]
            require(tuple(x.shape) == (10, 11, 768) and np.isfinite(x).all(), "Unexpected native Q-input layout")
            seed, kind = row["scene_seed"], row["kind"]
            late, protect = split_h(row, x)
            if ((kind == "rising_q1" and seed == DISCOVERY_SEED)
                    or (kind == "protected_q1" and seed in GUARD_Q1)
                    or (kind == "approach_q0" and seed in GUARD_Q0)):
                training_protected.append(protect)
            else:
                independent.append((row, late, protect))
            if kind == "rising_q1" and seed == DISCOVERY_SEED:
                primary_target.append(late)
            if kind == "protected_q1" and seed == REFERENCE_SEED:
                primary_reference.append(x[:, 6:10].reshape(-1, x.shape[-1]))
        guards = np.concatenate(training_protected)
        target = np.concatenate(primary_target)
        direction = target.mean(0) - np.concatenate(primary_reference).mean(0)
        require(guards.shape[1] == 768 and target.size > 0, "Missing the selected discovery and guard data")
        _, s, vh = np.linalg.svd(guards, full_matrices=False)
        exact = int((s > s[0] * np.finfo(np.float64).eps * max(guards.shape)).sum())
        capped = int((s > s[0] * RELATIVE_CUTOFF).sum())
        projected = project(direction, vh[:capped])
        full_norm, projected_norm = float(np.linalg.norm(direction)), float(np.linalg.norm(projected))
        row = {"layer": layer, "guard_rows": len(guards), "dimension": guards.shape[1], "numerical_rank": exact,
               "truncated_guard_rank": capped, "largest_sigma": float(s[0]), "smallest_sigma": float(s[-1]),
               "unprojected_contrast_norm": full_norm, "residual_contrast_norm": projected_norm,
               "residual_contrast_fraction": projected_norm / full_norm if full_norm else None, "observations": []}
        if projected_norm > 0:
            a = projected / projected_norm
            row["discovery_target_median_coefficient"] = float(np.median(np.einsum("ij,j->i", target, a)))
            row["fitting_guard_max_abs_coefficient"] = float(np.abs(np.einsum("ij,j->i", guards, a)).max())
            for record, late, protect in independent:
                score = np.einsum("ij,j->i", late, a) if late.size else None
                row["observations"].append({"scene_seed": record["scene_seed"], "noise_scene_seed": record["noise_scene_seed"],
                    "kind": record["kind"], "independent_left_pair": record["scene_seed"] == VALIDATION_SEED,
                    "late_median_coefficient": float(np.median(score)) if score is not None else None,
                    "late_same_sign_as_discovery_fraction":
                        float(np.mean(score * row["discovery_target_median_coefficient"] > 0)) if score is not None else None,
                    "early_or_protected_max_abs_coefficient": float(np.abs(np.einsum("ij,j->i", protect, a)).max())})
            row["independent_protection_peak"] = max(x["early_or_protected_max_abs_coefficient"] for x in row["observations"])
        results.append(row)
    return {"schema": "wsp-alarmclock-q-space-v1", "source_model": report["original_sha256"],
            "relative_svd_cutoff": RELATIVE_CUTOFF, "discovery_seed": DISCOVERY_SEED,
            "holdback_seed_within_development": VALIDATION_SEED, "paired_reference_seed": REFERENCE_SEED,
            "note": "One raw-affine input direction per layer; state and observed early commands are included in guards.",
            "layers": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), "Choose a new analysis result path")
    write_report(analyze(*load_archive(args.trace)), args.output)
