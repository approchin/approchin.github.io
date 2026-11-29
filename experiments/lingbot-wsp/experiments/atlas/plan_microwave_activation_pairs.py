#!/usr/bin/env python3
"""Align verified microwave opening commands with their policy query inputs."""

import argparse
import json
from pathlib import Path

from audit_capture import audit_development, replay
from measure_microwave_recovery import TASK, robot
from summarize import read_object, require, write_report


def commands(run):
    result = {}
    for ep in sorted(run.glob(f"{TASK}/{TASK}/rollouts/*/episode.json")):
        official = read_object(ep)
        timeline = [json.loads(line) for line in (ep.parent / "trajectory.jsonl").read_text().splitlines()]
        actions = [row for row in timeline if row["event"] == "executed_action"]
        require([row["timestep"] for row in actions] == list(range(official["timesteps"])), "Incomplete native action sequence")
        seed = official["actual_seed"]
        require(seed not in result, "Duplicate Development scene")
        result[seed] = (official, [row["action"] for row in actions])
    return result


def early_pull(actions, detected, arm):
    """Identify an observed complete outward-command chunk before detection."""
    for query in range(1, (detected + 1) // replay.ACTION_STEPS):
        start = query * replay.ACTION_STEPS
        window = actions[start:start + replay.ACTION_STEPS]
        if len(window) != replay.ACTION_STEPS or min(a[6] for a in window) >= 0.2:
            continue
        left_y = [(arm.forward(a[:6])[0] @ arm.tcp_offset)[1, 3] for a in (window[0], window[-1])]
        if left_y[1] < left_y[0]:
            return {"query": query, "outward_command_y_mm": float((left_y[1] - left_y[0]) * 1000)}
    return None


def align(recovery, control, actions, available, arm):
    rseed, cseed = recovery["seed"], control["seed"]
    _, rising = actions[rseed]
    _, stalled = actions[cseed]
    opened = recovery["followup"]["opening_action"]
    rq, token = divmod(opened, replay.ACTION_STEPS)
    rdetect, cdetect = recovery["stall"]["detection_action"], control["stall"]["detection_action"]
    delay_queries = rq - (rdetect // replay.ACTION_STEPS + 1)
    pair = {"recovery_seed": rseed, "control_seed": cseed, "opening_action": opened,
            "recovery_query": rq, "opening_token_zero_based": token, "post_detection_query_offset": delay_queries}
    if delay_queries < 0:
        return {**pair, "status": "opening_was_already_planned_before_stall_detection"}
    cq = cdetect // replay.ACTION_STEPS + 1 + delay_queries
    control_action = cq * replay.ACTION_STEPS + token
    if control_action >= len(stalled) or control_action > cdetect + control["followup"]["required"]:
        return {**pair, "control_query": cq, "status": "matching_control_command_outside_observed_followup"}
    d = rising[opened][6] - stalled[control_action][6]
    early = early_pull(rising, rdetect, arm)
    required = [(rseed, rq), (cseed, cq)]
    if early is not None:
        required.append((rseed, early["query"]))
    missing = [key for key in required if (TASK, *key) not in available]
    return {**pair, "control_query": cq, "control_action": control_action, "recovery_opening": rising[opened][6],
            "control_opening": stalled[control_action][6], "raw_opening_contrast": d,
            "simulator_clipped_opening_contrast": min(1, max(0, rising[opened][6])) - min(1, max(0, stalled[control_action][6])),
            "pre_detection_early_pull": early, "required_packets_seed_query": required, "unavailable_packets": missing,
            "status": "paired_packets_ready" if not missing and early is not None and d > 0 else "missing_usable_activation_evidence"}


def run(args):
    report = read_object(args.report)
    registered = read_object(args.registration)
    require(registered["pilot_started_at_registration"] is False
            and registered["deployed_protocol"]["source_sha256"] == report["source_sha256"]
            and registered["deployed_protocol"]["archive_reader_sha256"] == report["archive_reader_sha256"],
            "The observed mechanical gate must come from the preregistered code")
    gate = report["prospective_behavior_gate"]
    result = {"schema": "wsp-microwave-native-opening-pairs-v1", "behavior_gate_status": gate["status"],
              "model_velocity_axis_left_gripper_zero_based": replay.MODEL_TO_ROBOT[6],
              "robot_opening_command_axis_zero_based": 6, "pairs": []}
    if gate["status"] == "behavior_gate_passed":
        parsed, available = audit_development(args.capture, [TASK], 33)
        rows = {row["seed"]: row for row in report["episodes"]}
        outcomes = commands(args.capture)
        require(set(rows) == set(outcomes) == {d["actual_seed"] for d in parsed["episodes"]}, "Pilot archive differs from the measured gate")
        for seed, (episode, _) in outcomes.items():
            require(episode["official_success"] == rows[seed]["official_success"], "Original score recording differs")
        arm = robot.arms_from_urdf(args.urdf)["left"]
        for kind, selection in (("discovery", [gate["discovery"]]), ("held_development", gate["held_development"])):
            for pair in selection:
                alignment = align(rows[pair["recovery_seed"]], rows[pair["control_seed"]], outcomes, available, arm)
                result["pairs"].append({"role": kind, **alignment})
    write_report(result, args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("report", "registration", "capture", "urdf", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), "Choose a fresh Development alignment result")
    run(args)
