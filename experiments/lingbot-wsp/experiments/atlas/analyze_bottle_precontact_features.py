#!/usr/bin/env python3
"""Read paired Q0 expert contrasts at matching first-contact phases."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from summarize import CHECKPOINT_SHA, read_object, require, write_report


DISCOVERY = (3500017, 3200009)
EARLY_FAILURES = (3500002, 3500009)
EARLY_HOLD = 3200008
CALLS = (0, 5, 9)
LAYERS = (26, 35)
BEFORE_CONTACT = 3


def sha(value):
    return hashlib.sha256(value).hexdigest()


def input_cases(directory, manifest):
    width = manifest["raw_action_token_count"]
    expected_indices = np.arange(manifest["raw_action_token_start"], manifest["raw_action_token_stop_exclusive"])
    cases = {}
    for row in manifest["recordings"]:
        path = directory / row["activation_artifact"]
        require(row["task"] == "pick_dual_bottles" and row["chunk_index"] == 0 and
                row["saved_actions_exact"] and sha(path.read_bytes()) == row["activation_sha256"],
                "Expected the verified original Q0 artifact")
        require(row["raw_originally_executed_token_count"] == width, "The Q0 window includes unexecuted tokens")
        with np.load(path, allow_pickle=False) as raw:
            require(np.array_equal(raw["raw_action_token_indices"], expected_indices), "Q0 token indices changed")
            noise, action = raw["initial_flow_noise_bytes"], raw["action"]
            require(noise.shape == (7500,) and noise.dtype == np.uint8 and
                    sha(noise.tobytes()) == row["initial_flow_noise_sha256"], "Q0 BF16 replay noise differs")
            require(action.shape == (50, 14) and action.dtype == np.float32 and
                    sha(action.tobytes()) == row["full_returned_action_f32_sha256"], "Q0 replay commands differ")
            gates = {}
            for layer in LAYERS:
                name = "gate_input" if layer == 35 else f"gate_input_l{layer}"
                data = raw[manifest["raw_signal_keys"][name]]
                require(data.shape == (10, width, 768) and np.isfinite(data).all(), "Incomplete gate input")
                gates[layer] = data.astype(np.float64)
        seed = row["scene_seed"]
        require(seed not in cases, "Repeated Q0 recording")
        cases[seed] = gates
    return cases


def relative_contact_token(row):
    boundary = row["q0_deviation"]["first_left_finger_contact"]
    return None if boundary is None else boundary - BEFORE_CONTACT


def auc(failure, hold):
    if not failure or not hold:
        return None
    differences = np.subtract.outer(list(failure), list(hold))
    return float(np.mean((differences > 0) + 0.5 * (differences == 0)))


def measure(cases, motion, start, stop):
    failure, donor = DISCOVERY
    discovery_index = relative_contact_token(motion[failure])
    require(discovery_index == relative_contact_token(motion[donor]) and start <= discovery_index < stop,
            "The discovery pair must have the same observed contact timing")
    require([motion[s]["q2_state"] for s in (failure, donor, *EARLY_FAILURES, EARLY_HOLD)] ==
            ["empty_left", "normal_hold", "empty_left", "empty_left", "normal_hold"], "Unexpected physical categories")
    early_index = relative_contact_token(motion[EARLY_HOLD])
    require(all(relative_contact_token(motion[s]) == early_index for s in EARLY_FAILURES) and
            start <= early_index < stop and early_index != discovery_index, "Expected the frozen earlier contacts")
    other = {s: r for s, r in motion.items() if s not in DISCOVERY and r["q2_state"] in {"empty_left", "normal_hold"}}
    profiles = []
    for layer in LAYERS:
        for call in CALLS:
            def gate(seed, position):
                return cases[seed][layer][call, position - start]

            difference = gate(failure, discovery_index) - gate(donor, discovery_index)
            norm = float(np.linalg.norm(difference))
            require(norm > 0, "No observed difference in the discovery pair")
            direction = difference / norm
            all_scores = {}
            for label, candidates in (
                ("fixed_absolute_token", {seed: discovery_index for seed in other}),
                ("matched_contact_offset", {seed: relative_contact_token(r) for seed, r in other.items()}),
            ):
                scores, absent = {}, []
                for seed, token in candidates.items():
                    if token is not None and start <= token < stop:
                        scores[seed] = {"token": token, "dot": float(gate(seed, token) @ direction),
                                        "category": other[seed]["q2_state"]}
                    else:
                        absent.append(seed)
                values = {c: [r["dot"] for r in scores.values() if r["category"] == c]
                          for c in ("empty_left", "normal_hold")}
                all_scores[label] = {"auc": auc(values["empty_left"], values["normal_hold"]),
                                     "counts": {c: len(v) for c, v in values.items()}, "scores": scores,
                                     "outside_window": absent}
            phase = all_scores["matched_contact_offset"]
            absolute = all_scores["fixed_absolute_token"]["scores"]
            fixed_values = {category: [absolute[seed]["dot"] for seed, row in phase["scores"].items()
                                       if row["category"] == category]
                            for category in ("empty_left", "normal_hold")}
            phase["fixed_token_auc_on_same_scenes"] = auc(fixed_values["empty_left"], fixed_values["normal_hold"])
            early_control = gate(EARLY_HOLD, early_index)
            early_contrast = {}
            for seed in EARLY_FAILURES:
                diff = gate(seed, early_index) - early_control
                early_contrast[seed] = {"projection_over_discovery_norm": float(diff @ direction / norm),
                                        "cosine": float(diff @ direction / np.linalg.norm(diff)) if diff.any() else None}
            profiles.append({"physical_anchor": discovery_index, "layer": layer, "euler_call": call,
                             "discovery_difference_l2": norm, "early_anchor": early_index,
                             "early_same_token_contrasts": early_contrast, "descriptive_dev_scores": all_scores})
    return profiles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("probe", "motion", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    manifest_path = args.probe / "probe_manifest.json"
    manifest = read_object(manifest_path)
    start, stop = manifest["raw_action_token_start"], manifest["raw_action_token_stop_exclusive"]
    require(manifest["schema"] == "lingbot-phase-activation-window-v2" and manifest["original_sha256"] == CHECKPOINT_SHA
            and (start, stop) == (25, 41) and set(LAYERS) <= set(manifest["raw_layers"]), "Unexpected original Q0 probe")
    cases = input_cases(args.probe, manifest)
    motion = {row["seed"]: row for row in read_object(args.motion)["scenes"]}
    require(len(cases) == 24 and cases.keys() == motion.keys(), "Original physical and model cohort mismatch")
    profiles = measure(cases, motion, start, stop)
    write_report({"schema": "wsp-bottle-q0-precontact-descriptive-v1", "base_sha256": CHECKPOINT_SHA,
                  "sources": {"probe_manifest_sha256": sha(manifest_path.read_bytes()),
                              "analysis_source_sha256": sha(Path(__file__).read_bytes()),
                              "physical_evidence_sha256": sha(args.motion.read_bytes())},
                  "development_scenes": len(cases), "before_contact": BEFORE_CONTACT,
                  "discovery_failure_and_hold": DISCOVERY, "early_failures": EARLY_FAILURES, "early_hold": EARLY_HOLD,
                  "scope": "Descriptive projections from original Q0 inputs. Contact labels are offline. Independent validation, causal interventions and weight edits are separate.",
                  "profiles": profiles}, args.output)


if __name__ == "__main__":
    main()
