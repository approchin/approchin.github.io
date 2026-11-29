#!/usr/bin/env python3
"""Test frozen observed wrist directions against an independent Development batch."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from analyze_bottle_vision import VIEWS, digest, feature, read_inputs
from summarize import CHECKPOINT_SHA, LINGBOT_REVISION, read_object, require, write_report


def development_inputs(capture, screen_path, probe):
    audit_path = capture / "native_input_audit.json"
    manifest_path = probe / "visual_token_manifest.json"
    audit = read_object(audit_path)
    physical = read_object(screen_path)
    manifest = read_object(manifest_path)
    batch = physical["development_audit"]
    require(physical["schema"] == "wsp-original-bottle-q2-physical-screen-v1"
            and batch["publication_status"] == "complete"
            and batch["native_input_audit_sha256"] == digest(audit_path)
            and read_object(probe / audit_path.name) == audit
            and audit["base_sha256"] == CHECKPOINT_SHA
            and manifest["schema"] == "wsp-bottle-original-q2-vision-v1"
            and manifest["development_run_seed"] == audit["run_seed"]
            and manifest["lingbot_revision"] == LINGBOT_REVISION,
            "Development trace, activation and physical-screen receipts disagree")
    physical_rows = {(r["task"], r["seed"]): r for r in physical["episodes"]}
    audit_rows = {(r["task"], r["actual_seed"]): r for r in audit["episodes"]}
    require(physical_rows.keys() == audit_rows.keys()
            and len(physical_rows) == len(physical["episodes"]) == len(audit["episodes"]) == batch["committed"],
            "Development scene roster differs or repeats")
    q2 = {key: q for key, row in audit_rows.items() for q in row["queries"] if q["chunk_index"] == 2}
    activation_rows = {(r["task"], r["seed"]): r for r in manifest["records"]}
    require(len(activation_rows) == len(manifest["records"]) and activation_rows.keys() == q2.keys(),
            "Development activation roster differs from the issued Q2 queries")

    observations = []
    for key, row in sorted(physical_rows.items()):
        native_case = audit_rows[key]
        require(native_case["episode_sha256"] == row["sha256"]["episode.json"]
                and native_case["official_success"] == row["official_success"]
                and (row["q2_state"] != "no_q2") == (key in q2),
                f"Development physics differs from the original native episode at {key}")
        if key not in q2:
            continue
        act = activation_rows[key]
        query = q2[key]
        name = act["path"]
        require(act["query"] == 2 and Path(name).name == name
                and act["official_success"] == row["official_success"]
                and act["input_sha256"] == query["input_sha256"] == row["q2_input_hashes"]
                and act["noise_sha256"] == query["noise_sha256"] == row["q2_noise_sha256"],
                f"Development Q2 packet differs at {key}")
        command = act["left_gripper_in_state"]
        require(np.isfinite(command) and abs(command - row["q2_input"]["left_applied_grip"]) <= 0.0000501,
                f"Development input command differs from the action-99 telemetry at {key}")
        if row["q2_state"] == "empty_left" and not row["official_success"]:
            role = "empty"
        elif row["q2_state"] == "normal_hold" and row["official_success"]:
            role = "hold"
        else:
            continue
        group = (key[0], row["assets"]["{A}"], row["assets"]["{B}"], command)
        observations.append((group, role, key[1], feature(probe / name, act)))
    hashes = {"physical_screen": digest(screen_path), "native_input_audit": digest(audit_path),
              "visual_manifest": digest(manifest_path), "run_seed": audit["run_seed"]}
    return observations, hashes


def cohorts(observations):
    by_group = defaultdict(lambda: {"empty": [], "hold": []})
    for group, role, seed, feature_map in observations:
        by_group[group][role].append((seed, feature_map))
    return by_group


def mean(samples, view):
    return np.mean([features[view] for _, features in samples], axis=0)


def compare_views(observed, development):
    results = {}
    for view, name in enumerate(VIEWS):
        obs_empty = mean(observed["empty"], view)
        obs_hold = mean(observed["hold"], view)
        direction = obs_empty - obs_hold
        fresh = mean(development["empty"], view) - mean(development["hold"], view)
        norm = float(np.linalg.norm(direction))
        fresh_norm = float(np.linalg.norm(fresh))
        if norm == 0 or fresh_norm == 0:
            results[name] = {"status": "zero_role_contrast"}
            continue
        midpoint = 0.5 * (obs_empty + obs_hold)
        unit = direction / norm
        scores = {role: [{"seed": seed, "projection": float(np.dot(features[view] - midpoint, unit))}
                         for seed, features in development[role]] for role in ("empty", "hold")}
        a = np.asarray([row["projection"] for row in scores["empty"]])
        b = np.asarray([row["projection"] for row in scores["hold"]])
        gaps = a[:, None] - b[None, :]
        results[name] = {
            "status": "measured_on_independent_development",
            "mean_contrast_cosine": float(np.dot(direction, fresh) / (norm * fresh_norm)),
            "observed_contrast_norm": norm, "development_contrast_norm": fresh_norm,
            "rank_auc": float(np.mean((gaps > 0) + 0.5 * (gaps == 0))),
            "development_projections": scores,
        }
    return results


def compare(old, new):
    discovery, confirmation = cohorts(old), cohorts(new)
    require(not {seed for _, _, seed, _ in old} & {seed for _, _, seed, _ in new},
            "Observed and Development seed ranges overlap")
    output = []
    for key in sorted(discovery.keys() | confirmation.keys()):
        previous = discovery.get(key, {"empty": [], "hold": []})
        fresh = confirmation.get(key, {"empty": [], "hold": []})
        item = {"task": key[0], "asset_pair": key[1:3], "left_gripper_input": key[3],
                "observed_cases": {role: sorted(seed for seed, _ in samples) for role, samples in previous.items()},
                "independent_development_cases": {role: sorted(seed for seed, _ in samples)
                                                  for role, samples in fresh.items()}}
        if all(previous.values()) and all(fresh.values()):
            item["views"] = compare_views(previous, fresh)
            item["status"] = "independent_development_contrast"
        else:
            item["status"] = "missing_same_assets_and_command_in_one_cohort"
        output.append(item)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("observed-physical", "observed-probe", "observed-capture",
                 "development-screen", "development-probe", "development-capture", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), "Keep the earlier comparison report intact")
    old_cases, vectors, old_sources = read_inputs(
        args.observed_physical, args.observed_probe, args.observed_capture)
    roles = {"empty_failure": "empty", "successful_hold": "hold"}
    old = []
    for key, row in old_cases.items():
        if row["role"] in roles:
            group = (key[0], *row["asset_pair"], row["arms"]["left"]["model_state_command"])
            old.append((group, roles[row["role"]], key[1], vectors[key]))
    new, new_sources = development_inputs(args.development_capture, args.development_screen, args.development_probe)
    report = {"schema": "wsp-bottle-q2-independent-development-contrast-v1", "observed_sources": old_sources,
              "development_sources": new_sources,
              "method": "Frozen observed empty-minus-hold directions, tested on unique scenes in a distinct Development namespace.",
              "groups": compare(old, new)}
    write_report(report, args.output)


if __name__ == "__main__":
    main()
