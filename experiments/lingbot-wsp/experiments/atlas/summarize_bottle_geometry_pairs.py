#!/usr/bin/env python3
"""Audit the frozen Q0 geometry replay and report per-scene physical differences."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from statistics import median

import numpy as np

from summarize import read_object, require, write_report


BRANCHES = ("original", "minus", "plus")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_branch(folder, branch, expected_commands, expected_q0):
    path = folder / f"{branch}.receipt.json"
    if not path.is_file():
        return {"status": "missing"}, None
    receipt = read_object(path)
    require(receipt["branch"] == branch and receipt["new_official_scores"] == 0, "Unexpected diagnostic receipt")
    if not receipt["completed"]:
        return {"status": receipt.get("status", "incomplete"), "actions": receipt["actions"],
                "error": receipt.get("error")}, None
    physics = folder / f"{branch}.physics.jsonl.gz"
    require(receipt["actions"] == 50 and receipt["model_calls"] == 0 and
            receipt["issued_command_sha256"] == expected_commands and sha(physics) == receipt["physics_sha256"],
            "Completed receipt differs from the frozen command or the recorded trace")
    with gzip.open(physics, "rt", encoding="utf-8") as f:
        initial, *steps, boundary = map(json.loads, f)
    require(initial["event"] == "initial" and initial["q0_input_sha256"] == expected_q0 and
            boundary["event"] == "q1_boundary_no_query_issued" and len(steps) == 50 and
            all(r["event"] == "executed_action" and r["action_index"] == i for i, r in enumerate(steps)),
            "Initial observation or recorded action indices differ")
    commands = np.asarray([row["command"] for row in steps], dtype="<f4")
    require(commands.shape == (50, 14) and hashlib.sha256(commands.tobytes()).hexdigest() == expected_commands,
            "Executed command log differs from the frozen plan")
    return {"status": "complete", "actions": 50, "D49_mm": receipt["outcome"]["left"]["D49_mm"],
            "tilt_deg": receipt["outcome"]["left"]["bottle_axis_change_from_reset_at_49_deg"],
            "scene_steps": receipt["total_scene_steps"], "physics_sha256": receipt["physics_sha256"]}, steps


def cross_hand_contacts(action):
    return set(tuple(sorted(row[:2])) for row in action["state"]["contacts"] if row[2] and
               any(actor in row[:2] and any(body.startswith(prefix) for body in row[:2])
                   for actor, prefix in (("object/bottle1", "gripper/right/"), ("object/bottle2", "gripper/left/"))))


def comparison(rows, original, branch, result, baseline):
    sign = -1 if branch == "minus" else 1
    y = [row["measured_effect_vs_zero"]["left"]["measured_tcp_delta_in_native_command_axes_mm"][1]
         for row in rows[42:45]]
    for offset in range(40):
        same = rows[offset]["matched_zero_difference"]
        require(same["exact_recorded_fields"] and same["exact_drive_and_actual_f32"] and
                rows[offset]["scene_steps"] == original[offset]["scene_steps"], "Common prefix differences")
    return {"delta_D49_mm": result["D49_mm"] - baseline["D49_mm"],
            "delta_tilt_deg": result["tilt_deg"] - baseline["tilt_deg"], "delivered_left_y_mm_42_to_44": y,
            "three_action_delivery_frames_ge_1mm": sum(sign * value >= 1 for value in y),
            "max_right_tcp_change_mm": max(r["measured_effect_vs_zero"]["right"]["measured_tcp_distance_mm"] for r in rows[40:]),
            "max_right_bottle_change_mm": max(r["measured_effect_vs_zero"]["right"]["bottle_root_displacement_mm"] for r in rows[40:]),
            "new_cross_hand_contact_actions": [i for i in range(40, 50) if cross_hand_contacts(rows[i]) - cross_hand_contacts(original[i])],
            "scene_steps_delta": (result["scene_steps"] - baseline["scene_steps"]
                                  if result["scene_steps"] is not None and baseline["scene_steps"] is not None else None)}


def summarize(prereg, plan, root):
    require(prereg["design"]["action_window_half_open"] == [40, 47] and
            (plan["window_start"], plan["window_count"]) == (40, 7), "This analysis uses the preregistered fixed window")
    require([row["seed"] for row in prereg["roster"]] == [r["source"]["actual_seed"] for r in plan["scenes"]], "Roster differs")
    cases = []
    for i, (episode, spec) in enumerate(zip(prereg["roster"], plan["scenes"])):
        folder = root / f"seed{episode['seed']}"
        branches, traces = {}, {}
        require(spec["source"]["original_sha256"] == episode["source_members_sha256"] and
                spec["source"]["native_command_sha256"] == episode["q0_command_sha256"], "Original provenance differs")
        names = (*BRANCHES, "original_repeat") if i < plan["repeat_original_first"] else BRANCHES
        for branch in names:
            source = spec["branches"]["original" if branch == "original_repeat" else branch]
            branches[branch], traces[branch] = read_branch(folder, branch, source["command_sha256"],
                                                           spec["source"]["queries"][0]["input_sha256"])
        if traces["original"] is not None:
            for branch in ("minus", "plus"):
                if traces[branch] is not None:
                    branches[branch]["paired_effect"] = comparison(traces[branch], traces["original"], branch,
                                                                    branches[branch], branches["original"])
        cases.append({"seed": episode["seed"], "role": episode["role"], "branches": branches})
    totals = {}
    for role in ("target", "protection"):
        selected = [case for case in cases if case["role"] == role]
        totals[role] = {"planned": len(selected)}
        for branch in ("minus", "plus"):
            effects = [c["branches"][branch]["paired_effect"] for c in selected if "paired_effect" in c["branches"][branch]]
            totals[role][branch] = {"measured": len(effects), "with_two_delivery_frames": sum(e["three_action_delivery_frames_ge_1mm"] >= 2 for e in effects),
                                    "median_delta_D49_mm": median(e["delta_D49_mm"] for e in effects) if effects else None,
                                    "count_D49_reduced_at_least_10mm": sum(e["delta_D49_mm"] <= -10 for e in effects)}
    return cases, totals


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("preregistration", "plan", "results", "output"):
        p.add_argument(f"--{arg}", required=True, type=Path)
    args = p.parse_args()
    cases, totals = summarize(read_object(args.preregistration), read_object(args.plan), args.results)
    write_report({"schema": "wsp-frozen-bottle-geometry-paired-summary-v1", "plan_sha256": sha(args.plan),
                  "preregistration_sha256": sha(args.preregistration), "cases": cases, "totals": totals,
                  "scope": "Original versus perturbed archived commands through the same simulator controller; diagnostic development scenes only."}, args.output)


if __name__ == "__main__":
    main()
