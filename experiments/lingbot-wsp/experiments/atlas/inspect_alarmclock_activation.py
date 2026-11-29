#!/usr/bin/env python3
"""Check whether the observed lift signature transfers between clock assets."""

import argparse
from pathlib import Path

import numpy as np

from audit_capture import replay
from compare_activation_sites import contrast
from summarize import read_object, require, write_report


TASK = "click_alarmclock"
ASSETS = ("046_alarm-clock/base1", "046_alarm-clock/base3")
TOKENS = 6


def development_groups(diagnostics, records):
    groups = {asset: {"lift": [], "success": [], "other_failure": []} for asset in ASSETS}
    for row in diagnostics["episodes"]:
        seed = row["actual_seed"]
        key = (TASK, seed, 1)
        query = row["q1"]
        if (row["cohort"] != "new_development" or row["side"] != "left" or row["asset"] not in groups
                or not row["anchor_eligible"] or not query["physically_closed_at_input"] or query["earlier_alarm_contact"]):
            continue
        record = records[key]
        require(record["arm"] == row["side"] and record["asset"] == row["asset"]
                and record["official_success"] == row["official_success"] and record["episode_steps"] == row["steps"]
                and record["input_sha256"] == query["input_sha256"]
                and record["initial_flow_noise_sha256"] == query["noise_sha256"],
                f"Physical and activation receipts differ for development seed {seed}")
        if record["episode_steps"] - record["timestep"] < TOKENS:
            continue
        if row["official_success"]:
            label = "success"
        elif row["eligible"] and row["window"]["raw_rise_over_10mm"]:
            label = "lift"
        elif row["eligible"]:
            label = "other_failure"
        else:
            continue
        groups[row["asset"]][label].append(key)
    return groups


def projections(keys, features, groups, early):
    variants = []
    for name in features:
        vectors = {key: value[name] for key, value in keys.items()}
        for fit_asset, evaluation_asset in (ASSETS, ASSETS[::-1]):
            fit, evaluate = groups[fit_asset], groups[evaluation_asset]
            positive = np.stack([vectors[key] for key in fit["lift"]]).mean(0)
            negative = np.stack([vectors[key] for key in fit["success"]]).mean(0)
            difference = positive - negative
            norm = float(np.sqrt(np.sum(difference ** 2, dtype=np.float64)))
            if norm == 0:
                variants.append({"feature": name, "discovery_asset": fit_asset, "evaluation_asset": evaluation_asset,
                                 "reason": "discovery means coincide"})
                continue
            midpoint, orientation = (positive + negative) * 0.5, difference / norm

            def score(key):
                return float(np.sum((vectors[key] - midpoint) * orientation, dtype=np.float64))

            held = {label: [{"seed": key[1], "projection": score(key)} for key in members]
                    for label, members in evaluate.items()}
            pairs = np.subtract.outer([row["projection"] for row in held["lift"]],
                                     [row["projection"] for row in held["success"]])
            variants.append({"feature": name, "discovery_asset": fit_asset, "evaluation_asset": evaluation_asset,
                             "discovery_mean_gap": norm, "evaluation": held,
                             "evaluation_pair_concordance": float(((pairs > 0) + 0.5 * (pairs == 0)).mean()),
                             "evaluation_lift_above_midpoint": sum(row["projection"] > 0 for row in held["lift"]),
                             "evaluation_success_above_midpoint": sum(row["projection"] > 0 for row in held["success"]),
                             "earlier_protected_queries_above_midpoint": sum(score(key) > 0 for key in early)})
    return variants


def inspect(folder, diagnosis):
    manifest = read_object(folder / "probe_manifest.json")
    require(manifest["original_sha256"] == replay.SOURCE_SHA and manifest["scope"] == "development capture",
            "Expected the new original-model Development activation ledger")
    records = {(row["task"], row["scene_seed"], row["chunk_index"]): row for row in manifest["recordings"]}
    require(len(records) == len(manifest["recordings"]), "Duplicate activation query")
    groups = development_groups(read_object(diagnosis), records)
    require(all(len(asset["lift"]) >= 2 and asset["success"] for asset in groups.values()),
            "Need at least two observed lifts and a matched success in both development assets")
    early = sorted(key for key in records if key[0] == TASK and key[2] == 0 and records[key]["arm"] == "left")
    selected = sorted({key for group in groups.values() for rows in group.values() for key in rows} | set(early))
    layers = manifest["raw_layers"]
    names = ["down_input" if layer == 35 else f"down_input_l{layer}" for layer in layers] + ["readout_input"]
    features = {}
    for key in selected:
        item = records[key]
        path = folder / item["activation_artifact"]
        require(item["saved_actions_exact"] and replay.hash_file(path) == item["activation_sha256"],
                f"Unverified replay for {key}")
        with np.load(path, allow_pickle=False) as data:
            observed = {name: data[name][:, :TOKENS].astype(np.float64) for name in names}
        require(all(value.shape[:2] == (replay.DENOISE_STEPS, TOKENS) and np.isfinite(value).all()
                    for value in observed.values()), f"Invalid activation window for {key}")
        features[key] = {name: values.mean((0, 1)) for name, values in observed.items()}
    lifts = [key for asset in groups.values() for key in asset["lift"]]
    guards = early + [key for asset in groups.values() for label in ("success", "other_failure") for key in asset[label]]
    return {"schema": "wsp-alarmclock-development-activation-v1", "scope": "observational development only",
            "common_executed_prefix": TOKENS, "groups": groups, "earlier_protected_queries": early,
            "natural_channel_screens": [contrast(folder, lifts, guards, TOKENS, layer) for layer in layers],
            "cross_asset_direction_checks": projections(features, names, groups, early)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--diagnosis", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error("Choose a new result file")
    write_report(inspect(args.probe, args.diagnosis), args.output)
