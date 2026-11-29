#!/usr/bin/env python3
"""Trace early Q1 lifts and returns against the official observed Alarm Clock outcomes."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path

from inspect_failure_candidates import inspect_archives, press


TASK = "click_alarmclock"
FINGER_CLOSED_MM = 1.0


def measurements(initial, states):
    reference = press(initial, states)
    side = reference["active_side"]
    target = initial["task_reference"]["center_world_m"]
    tcp = [state["tcp_world"][side] for state in states]
    fingers = [[value * 1000 for value in state["grippers"][side]["finger_qpos"]] for state in states]
    result = {
        "pattern": reference["pattern"],
        "active_side": side,
        "first_sampled_finger_contact": reference["first_finger_contact"],
        "first_sampled_closed_contact_in_button_region": reference["first_button_contact_with_closed_command"],
        "q1_start_after_action49": None,
        "early_q1": None,
    }
    if len(tcp) > 49:
        pose = tcp[49]
        result["q1_start_after_action49"] = {
            "tcp_relative_button_mm": [round((x - center) * 1000, 4) for x, center in zip(pose[:3], target)],
            "tcp_quaternion_wxyz": pose[3:],
            "gripper_command": states[49]["grippers"][side]["command"],
            "finger_qpos_mm": [round(value, 4) for value in fingers[49]],
        }
    if len(tcp) <= 56:
        return result

    delta = [(pose[2] - tcp[50][2]) * 1000 for pose in tcp]
    stop = min(100, len(tcp))
    interval = range(50, stop)
    peak = max(interval, key=delta.__getitem__)
    returned = next((step for step in range(57, stop) if delta[step] <= 0), None)
    closed = next((step for step in range(49, stop) if max(map(abs, fingers[step])) <= FINGER_CLOSED_MM), None)
    result["early_q1"] = {
        "z_delta_from_action50_mm": {str(step): round(delta[step], 4)
                                    for step in (55, 56, 60, 63, 66, 67, 75, 99) if step < stop},
        "both_early_samples_above_action50": delta[55] > 0 and delta[56] > 0,
        "first_return_at_or_below_action50_z_after56": returned,
        "first_physical_finger_closure_from_q1_input": closed,
        "peak_action": peak,
        "peak_delta_from_action50_mm": round(delta[peak], 4),
        "last_sampled_q1_action": stop - 1,
    }
    return result


def pose_difference(a, b):
    ea = a["measurements"]["q1_start_after_action49"]
    eb = b["measurements"]["q1_start_after_action49"]
    pa = ea["tcp_relative_button_mm"]
    pb = eb["tcp_relative_button_mm"]
    qa = ea["tcp_quaternion_wxyz"]
    qb = eb["tcp_quaternion_wxyz"]
    cosine = abs(sum(x * y for x, y in zip(qa, qb))) / (math.hypot(*qa) * math.hypot(*qb))
    return round(math.dist(pa, pb), 4), round(math.degrees(2 * math.acos(min(1.0, cosine))), 4)


def measure(paths):
    checked = inspect_archives(paths, {TASK}, readers={TASK: measurements})
    task = checked["examined_tasks"][TASK]
    rows = task["episodes"]
    positives = [row for row in rows
                 if (row["measurements"].get("early_q1") or {}).get("both_early_samples_above_action50")]
    control_cases = []
    for row in positives:
        if not row["success"]:
            continue
        neighbors = []
        for other in rows:
            if (other["success"] or other["scene_parameters"] != row["scene_parameters"]
                    or not other["measurements"].get("q1_start_after_action49")):
                continue
            distance, angle = pose_difference(row, other)
            neighbors.append({"slot": other["slot"], "seed": other["seed"], "position_difference_mm": distance,
                              "orientation_difference_deg": angle, "failure_signature": other["measurements"]["pattern"]})
        control_cases.append({"seed": row["seed"], "slot": row["slot"],
                              "same_asset_and_arm_failures": sorted(neighbors, key=lambda case: case["position_difference_mm"])})
    return {
        "schema": "wsp-alarmclock-observed-lift-recovery-v1",
        "condition": "Official Randomized, original policy, publicly observed cases.",
        "measurement": "Zero-based action-end samples. A missing later sample remains missing. Wrist motion is measured against action 50, not a simulated policy input.",
        "coverage": checked["coverage"],
        "early_upward_cases": dict(Counter("success" if row["success"] else "failure" for row in positives)),
        "early_upward_then_success": control_cases,
        "episodes": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps(measure(args.archives), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
