#!/usr/bin/env python3
"""Compare raw expert channels on recorded target and protected queries."""

import argparse
from pathlib import Path

import numpy as np

from audit_capture import replay
from probe_phase import anchor
from summarize import read_object, write_report


def contrast(folder, targets, protects, tokens, layer=35):
    manifest = read_object(folder / "probe_manifest.json")
    records = {(row["task"], row["scene_seed"], row["chunk_index"]): row for row in manifest["recordings"]}
    chosen = targets + protects
    if (len(set(chosen)) != len(chosen) or set(chosen) - records.keys()
            or manifest["original_sha256"] != replay.SOURCE_SHA
            or layer not in manifest.get("raw_layers", [35])
            or not 1 <= tokens <= manifest["terminal_action_tokens"]):
        raise ValueError("Select distinct, verified observations with available per-token activations")
    rms, mean, maxima = [], [], []
    groups = []
    for key in chosen:
        row = records[key]
        path = folder / row["activation_artifact"]
        if not row["saved_actions_exact"] or replay.hash_file(path) != row["activation_sha256"]:
            raise ValueError(f"Unverified activation snapshot for {key}")
        with np.load(path, allow_pickle=False) as data:
            feature = "down_input" if layer == 35 else f"down_input_l{layer}"
            values = data[feature][:, :tokens].astype(np.float64)
        if values.shape != (replay.DENOISE_STEPS, tokens, 2752) or not np.isfinite(values).all():
            raise ValueError(f"Invalid expert layer {layer} activations for {key}")
        rms.append(np.sqrt(np.square(values).mean((0, 1))))
        mean.append(values.mean((0, 1)))
        maxima.append(np.abs(values).max((0, 1)))
        groups.append({"task": key[0], "seed": key[1], "chunk": key[2], "arm": row["arm"],
                       "success": row["official_success"], "gripper_at_query": row["gripper_at_query"],
                       "executed_actions_in_window": min(tokens, row["episode_steps"] - row["timestep"])})
    n = len(targets)
    target_rms = np.stack(rms[:n])
    target_mean = np.stack(mean[:n])
    protect_rms = np.stack(rms[n:]).max(0)
    protect_peak = np.stack(maxima[n:]).max(0)
    target_minimum = target_rms.min(0)
    dominance = target_minimum / (protect_rms + 0.001)
    finite_ratio = target_minimum[protect_rms > 0] / protect_rms[protect_rms > 0]
    consistent = (np.abs(target_mean) >= 0.35 * target_rms).all(0)
    consistent &= (np.sign(target_mean) == np.sign(target_mean[0])).all(0)
    retained = np.flatnonzero(consistent & (target_minimum >= 0.01) & (dominance >= 2.5))
    top = retained[np.argsort(-dominance[retained], kind="stable")[:12]]
    return {"schema": "lingbot-expert-contrast-v1", "observational_only": True, "layer": layer,
            "first_action_tokens": tokens, "targets": groups[:n], "protected": groups[n:],
            "screen": {"minimum_target_to_protected_rms_with_floor": 2.5, "protected_rms_floor": 0.001,
                       "minimum_target_rms": 0.01, "minimum_mean_to_rms_same_sign": 0.35},
            "maximum_minimum_target_rms": float(target_minimum.max()),
            "maximum_target_to_nonzero_protected_rms": float(finite_ratio.max()) if finite_ratio.size else None,
            "channels_protected_rms_zero_with_nonzero_target_rms": int(np.count_nonzero(
                (protect_rms == 0) & (target_minimum > 0))),
            "channels_passing_observed_screen": len(retained),
            "channels": [{"index": int(j), "target_rms": target_rms[:, j].tolist(),
                          "target_mean": target_mean[:, j].tolist(), "protected_max_rms": float(protect_rms[j]),
                          "protected_peak": float(protect_peak[j]), "rms_ratio": float(dominance[j])} for j in top]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--target", action="append", type=anchor, required=True)
    parser.add_argument("--protect", action="append", type=anchor, required=True)
    parser.add_argument("--tokens", type=int, default=18)
    parser.add_argument("--layer", type=int, default=35)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if len(args.target) < 2 or (args.output and args.output.exists()):
        parser.error("Compare at least two target observations and choose a new report path")
    write_report(contrast(args.probe, args.target, args.protect, args.tokens, args.layer), args.output)
