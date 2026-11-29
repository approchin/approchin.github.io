#!/usr/bin/env python3
"""Measure the pre-contact effect of the locked edit in the public Bell pilot."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import median

import numpy as np

from audit_bell_validation_action_traces import compare, read_trials
from measure_alarmclock import arms_from_urdf, rounded


Q1_START, Q1_END = 50, 100
EARLY = range(Q1_START, Q1_START + 4)
ARM_JOINTS = {"left": slice(0, 6), "right": slice(7, 13)}


def contact_step(actions):
    return next(
        (step for step, row in sorted(actions.items()) if row["bell_geometry"]["contact_points"] > 0),
        None,
    )


def target_xyz(rows, key, side, arm):
    joints = ARM_JOINTS[side]
    return np.asarray([
        (arm.forward(row[key][joints])[0] @ arm.tcp_offset)[:3, 3] for row in rows
    ]) * 1000


def geometry_xyz(rows, key):
    return np.asarray([row["bell_geometry"][key] for row in rows]) * 1000


def window(original, edited, steps, active, arms):
    rows = [[actions[t] for t in steps] for actions in (original, edited)]
    selected = arms[active]
    command_delta, tracking_error = {}, []
    for side, arm in arms.items():
        command_delta[side] = target_xyz(rows[1], "action", side, arm) - target_xyz(rows[0], "action", side, arm)
    measured_relative = [geometry_xyz(data, "tcp_minus_bell_top_m") for data in rows]
    for data in rows:
        predicted = target_xyz(data, "actual_joint_state_after", active, selected)
        recorded = geometry_xyz(data, "tcp_world_m")
        tracking_error.extend(np.linalg.norm(predicted - recorded, axis=1))
    actual_delta = measured_relative[1] - measured_relative[0]
    active_delta = command_delta[active]
    other = next(side for side in arms if side != active)
    return {
        "first_action": steps[0],
        "last_action": steps[-1],
        "active_target_mean_delta_xyz_mm": rounded(active_delta.mean(axis=0)),
        "active_target_first_delta_xyz_mm": rounded(active_delta[0]),
        "active_measured_mean_delta_xyz_relative_to_button_mm": rounded(actual_delta.mean(axis=0)),
        "other_arm_max_target_displacement_mm": round(float(np.linalg.norm(command_delta[other], axis=1).max()), 6),
        "maximum_fk_error_against_recorded_active_tcp_mm": round(float(max(tracking_error)), 6),
    }


def pair(row, trials, arms):
    audit = compare(row, trials)
    seed, active = audit["seed"], audit["arm"]
    original = trials["original", seed][2]
    edited = trials["candidate", seed][2]
    hits = contact_step(original), contact_step(edited)
    if hits != (row["original_first_fingertip_contact_action"], row["candidate_first_fingertip_contact_action"]):
        raise ValueError("Observed contact indices differ from the archived summary")
    same_input = 1 in audit["identical_input_query_indices"]
    before_contact = min((step for step in hits if step is not None), default=Q1_END)
    steps = [
        step for step in range(Q1_START, min(Q1_END, before_contact))
        if step in original and step in edited
    ]
    return {
        "seed": seed,
        "active_arm": active,
        "original_success": row["original_success"],
        "edited_success": row["candidate_success"],
        "first_fingertip_contact_action": {"original": hits[0], "edited": hits[1]},
        "matched_q1_input_and_noise": same_input,
        "common_pre_contact_actions_in_q1": len(steps),
        "fixed_first_four_pre_contact": window(original, edited, list(EARLY), active, arms)
        if same_input and len(steps) >= len(EARLY) else None,
    }


def describe(rows):
    windows = [r["fixed_first_four_pre_contact"] for r in rows if r["fixed_first_four_pre_contact"]]
    counts = Counter(
        "no_sampled_contact" if step is None else f"q{step // 50}"
        for step in (r["first_fingertip_contact_action"]["edited"] for r in rows)
    )
    return {
        "pairs": len(rows),
        "edited_first_contact_counts": dict(sorted(counts.items())),
        "matched_q1_input_and_noise": sum(r["matched_q1_input_and_noise"] for r in rows),
        "fixed_first_four_pre_contact_pairs": len(windows),
        "median_active_target_z_change_mm": median(
            w["active_target_mean_delta_xyz_mm"][2] for w in windows
        ) if windows else None,
        "median_active_measured_z_change_relative_to_button_mm": median(
            w["active_measured_mean_delta_xyz_relative_to_button_mm"][2] for w in windows
        ) if windows else None,
        "max_other_arm_target_displacement_mm": max(
            (w["other_arm_max_target_displacement_mm"] for w in windows), default=None
        ),
        "max_fk_error_against_recorded_active_tcp_mm": max(
            (w["maximum_fk_error_against_recorded_active_tcp_mm"] for w in windows), default=None
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", nargs=2, type=Path)
    parser.add_argument("--urdf", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary, trials = read_trials(args.archives)
    arms = arms_from_urdf(args.urdf)
    rows = [pair(row, trials, arms) for row in summary["scenes"]]
    grouped = defaultdict(list)
    for row in rows:
        outcomes = row["original_success"], row["edited_success"]
        grouped[(row["active_arm"], outcomes)].append(row)
    labels = {(True, True): "preserved", (False, True): "repaired",
              (False, False): "persistent_failure", (True, False): "regressed"}
    result = {
        "schema": "wsp-observed-bell-q1-paired-contact-approach-v1",
        "scope": "Previously observed public validation trajectories. The first four Q1 actions "
        "require identical policy inputs and initial noise and end before either sampled contact. "
        "Targets are FK applied to official commands. Measured positions are actual action-end TCP "
        "samples relative to the bell button. Effects later in the episode can include feedback.",
        "candidate_sha256": summary["candidate_sha256"],
        "original_panel_sha256": summary["original_panel_sha256"],
        "groups": {
            f"{side}_{labels[outcomes]}": describe(group)
            for (side, outcomes), group in sorted(grouped.items())
        },
        "rows": rows,
    }
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(result["groups"], sort_keys=True))


if __name__ == "__main__":
    main()
