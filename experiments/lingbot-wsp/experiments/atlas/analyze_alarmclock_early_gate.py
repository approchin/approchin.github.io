#!/usr/bin/env python3
"""Test whether an early Q1 gate direction transfers to an unseen clock asset."""

import argparse
from contextlib import ExitStack
import hashlib
import io
import json
from pathlib import Path
import tarfile

import numpy as np

from inspect_alarmclock_activation import ASSETS, TASK, development_groups, replay
from summarize import read_object, require, write_report


COMMANDS = 5


def read_features(parts, diagnosis):
    with ExitStack() as stack:
        members = {}
        for path in parts:
            archive = stack.enter_context(tarfile.open(path, "r:gz"))
            for item in archive.getmembers():
                if item.isfile():
                    name = item.name.removeprefix("./")
                    require(name not in members, "Repeated activation archive member")
                    members[name] = archive, item

        def contents(name):
            archive, item = members[name]
            return archive.extractfile(item).read()

        manifest = json.loads(contents("expert_probe/probe_manifest.json"))
        require(manifest["original_sha256"] == replay.SOURCE_SHA
                and manifest["scope"] == "development capture", "Expected original Development activations")
        records = {(row["task"], row["scene_seed"], row["chunk_index"]): row for row in manifest["recordings"]}
        require(len(records) == len(manifest["recordings"]), "Repeated activation query")
        groups = development_groups(diagnosis, records)
        earlier = {asset: sorted(key for key, row in records.items()
                                 if key[0] == TASK and key[2] == 0 and row["asset"] == asset and row["arm"] == "left")
                   for asset in ASSETS}
        selected = {key for group in groups.values() for group_rows in group.values() for key in group_rows}
        selected.update(key for keys in earlier.values() for key in keys)
        layers = manifest["raw_layers"]
        names = {layer: "gate_input" if layer == 35 else f"gate_input_l{layer}" for layer in layers}
        arrays = {}
        for key in sorted(selected):
            recording = records[key]
            path = "expert_probe/" + recording["activation_artifact"]
            payload = contents(path)
            require(recording["saved_actions_exact"] and hashlib.sha256(payload).hexdigest() == recording["activation_sha256"],
                    "An original command or activation receipt is inconsistent")
            with np.load(io.BytesIO(payload), allow_pickle=False) as data:
                arrays[key] = {layer: data[name][:, :COMMANDS].astype(np.float64) for layer, name in names.items()}
            require(all(arr.shape == (replay.DENOISE_STEPS, COMMANDS, 768) and np.isfinite(arr).all()
                        for arr in arrays[key].values()), "Incomplete early gate input")
    return arrays, groups, earlier, layers


def guards(arrays, layer, group, earlier):
    reference = [arrays[key][layer].reshape(-1, 768)
                 for key in [*group["success"], *group["other_failure"], *earlier]]
    first = [arrays[key][layer][:, 0] for key in group["lift"]]
    return np.concatenate([*reference, *first], axis=0)


def contrast(arrays, layer, group):
    def temporal_change(key):
        features = arrays[key][layer]
        return (features[:, 1:] - features[:, :1]).mean((0, 1))

    lift = np.stack([temporal_change(key) for key in group["lift"]]).mean(0)
    success = np.stack([temporal_change(key) for key in group["success"]]).mean(0)
    return lift - success


def evaluate_projection(project, arrays, layer, held_group, held_earlier):
    projected = [project(arrays[key][layer][:, 1:]) for key in held_group["lift"]]
    targets = np.stack(projected)
    target_means = targets.mean((1, 2))
    protection = project(guards(arrays, layer, held_group, held_earlier))
    require(np.isfinite(targets).all() and np.isfinite(protection).all(), "Non-finite gate projection")
    protection_peak = float(np.max(np.abs(protection)))
    weakest_target = float(target_means.min())
    return {
        "holdout_case_mean_target_min": weakest_target,
        "holdout_case_mean_target_max": float(target_means.max()),
        "holdout_target_row_min": float(targets.min()),
        "holdout_protected_abs_peak": protection_peak,
        "weakest_target_to_protected_peak": weakest_target / protection_peak if protection_peak else None,
        "holdout_all_target_means_exceed_protection": weakest_target > protection_peak,
    }


def directional_projection(direction):
    def project(values):
        return np.sum(values * direction, axis=-1)
    return project


def early_gate_context_product(gate, arrays, layer, group):
    """Mimic a SwiGLU unit using independent temporal and first-token context axes."""
    lift_context = np.stack([arrays[key][layer][:, 0] for key in group["lift"]]).mean((0, 1))
    normal_context = np.stack([arrays[key][layer][:, 0] for key in group["success"]]).mean((0, 1))
    context = lift_context - normal_context
    context -= (context * gate).sum() * gate
    context_norm = float(np.linalg.norm(context))
    require(context_norm > 0, "No independent first-token context direction")
    context /= context_norm
    targeted = np.stack([arrays[key][layer][:, 1:] for key in group["lift"]])
    gate_project, context_project = directional_projection(gate), directional_projection(context)
    gate_scale = float(np.sqrt(np.mean(gate_project(targeted) ** 2)))
    context_scale = float(np.sqrt(np.mean(context_project(targeted) ** 2)))
    require(gate_scale > 0 and context_scale > 0, "Degenerate gate product")

    def unsigned(values):
        g = gate_project(values) / gate_scale
        silu = g / (1 + np.exp(-np.clip(g, -80, 80)))
        return silu * context_project(values) / context_scale

    sign = 1.0 if unsigned(targeted).mean() >= 0 else -1.0

    def project(values):
        return sign * unsigned(values)

    return project


def analyze(parts, diagnosis):
    arrays, groups, earlier, layers = read_features(parts, diagnosis)
    findings = []
    for layer in layers:
        for fit, held in (ASSETS, ASSETS[::-1]):
            group = groups[fit]
            require(bool(group["lift"]) and bool(group["success"]) and bool(groups[held]["lift"]),
                    "Both clock assets need real rising failures and reference successes")
            raw = contrast(arrays, layer, group)
            native_norm = float(np.linalg.norm(raw))
            protected = guards(arrays, layer, group, earlier[fit])
            norms = np.linalg.norm(protected, axis=1)
            require(native_norm > 0 and (norms > 0).all(), "Degenerate activation direction")
            unit_rows = protected / norms[:, None]
            _, singular, basis = np.linalg.svd(unit_rows, full_matrices=False)
            tolerance = np.finfo(np.float64).eps * max(unit_rows.shape) * singular[0]
            rank = int((singular > tolerance).sum())
            basis = basis[:rank]
            coefficients = np.sum(basis * raw, axis=1)
            residual = raw - np.sum(coefficients[:, None] * basis, axis=0)
            fraction = float(np.linalg.norm(residual) / native_norm)
            row = {
                "layer": layer, "fit_asset": fit, "held_out_development_asset": held,
                "fit_guard_rows": len(protected), "fit_guard_rank": rank, "residual_direction_fraction": fraction,
                "unconstrained_direction": evaluate_projection(
                    directional_projection(raw / native_norm), arrays, layer, groups[held], earlier[held]),
                "guard_nullspace_direction": None,
                "gate_times_first_context": None,
            }
            if rank < raw.size and fraction > np.finfo(np.float64).eps * raw.size:
                unit = residual / np.linalg.norm(residual)
                row["maximum_fit_guard_projection"] = float(np.abs(np.sum(protected * unit, axis=-1)).max())
                row["guard_nullspace_direction"] = evaluate_projection(
                    directional_projection(unit), arrays, layer, groups[held], earlier[held])
                product = early_gate_context_product(unit, arrays, layer, group)
                row["gate_times_first_context"] = evaluate_projection(product, arrays, layer, groups[held], earlier[held])
            findings.append(row)
    return {
        "schema": "wsp-alarmclock-early-gate-asset-transfer-v1",
        "scope": "Original A100 Development activations. Each fit excludes the other clock asset entirely.",
        "source_parts": [{"archive": path.name, "sha256": replay.hash_file(path)} for path in parts],
        "tested_action_tokens": [1, 2, 3, 4], "protected_first_action_token": 0,
        "groups": {asset: {label: len(keys) for label, keys in group.items()} for asset, group in groups.items()},
        "earlier_protected_queries": {asset: len(keys) for asset, keys in earlier.items()},
        "findings": findings,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--activation-part", type=Path, action="append", required=True)
    parser.add_argument("--diagnosis", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), "Choose a new analysis file")
    result = analyze(args.activation_part, read_object(args.diagnosis))
    result["physical_diagnosis_sha256"] = replay.hash_file(args.diagnosis)
    write_report(result, args.output)


if __name__ == "__main__":
    main()
