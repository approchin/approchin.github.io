#!/usr/bin/env python3
"""Measure bell contact and late motion on scored original Development replays."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from measure_alarmclock import alarm_contacts, digest
from summarize import read_object, require, write_report


def measure_episode(saved, episode, role):
    summary = read_object(saved / "atlas.json")
    raw = (saved / "physics.jsonl.gz").read_bytes()
    require(summary["telemetry"]["status"] == "complete" and digest(raw) == summary["telemetry"]["sha256"],
            "The recorded bell telemetry is incomplete or differs from the scored original")
    rows = [json.loads(line) for line in gzip.decompress(raw).splitlines()]
    head = rows[0]["state"]
    executed = [row["state"] for row in rows[1:] if row["event"] == "executed_action"]
    require(len(executed) == episode["timesteps"] and [row["action_index"] for row in executed] == list(range(len(executed))),
            "Original actions and physical timestamps do not align")
    press = head["task_reference"]
    side = press["closed_command_side"]
    require(press["actor"] == "bell" and side == episode["scene_parameters"]["{a}"] and side in ("left", "right"),
            "Missing real bell-top reference")
    center = np.array(press["center_world_m"])
    relative = 1000*(np.array([row["tcp_world"][side][:3] for row in executed])-center)
    names = head["grippers"][side]
    fingers = set(names["driven_contact_bodies"] + names["fixed_contact_bodies"])
    body = head["actors"]["bell"]["body"]
    contacts = [i for i,row in enumerate(executed) if alarm_contacts(row, body, fingers)]
    closed = [max(abs(q) for q in row["grippers"][side]["finger_qpos"]) <= .001 for row in executed]
    late = None
    if len(executed) >= 100:
        late = {"last_action_index":99,"wrist_minus_bell_top_xyz_mm":relative[99].tolist(),
                "wrist_displacement_actions_89_to_99_mm":float(np.linalg.norm(relative[99]-relative[89])),
                "both_fingers_closed_through_89_to_99":all(closed[89:100]),
                "prior_fingertip_contact":bool(alarm_contacts(head["state"],body,fingers) or any(i<100 for i in contacts))}
    return {"seed":episode["actual_seed"],"role":role,"arm":side,"asset":episode["scene_parameters"]["{A}"],
            "official_success":episode["official_success"],"steps":episode["timesteps"],
            "first_closed_action":closed.index(True) if any(closed) else None,
            "first_fingertip_contact_action":contacts[0] if contacts else None,
            "first_contact_wrist_height_above_bell_mm":float(relative[contacts[0],2]) if contacts else None,
            "q2":late,"physics_sha256":summary["telemetry"]["sha256"]}


def measure(folder):
    catalog = read_object(folder / "capture_summary.json")
    results = []
    for case in catalog["records"]:
        if case["status"] != "captured":
            continue
        receipt_path = (folder / case["receipt"]).resolve(strict=True)
        require(receipt_path.is_relative_to(folder.resolve()), "Capture receipt escapes the original replay root")
        receipt = read_object(receipt_path)
        episode = receipt["episode"]
        require(receipt["scored_on_capture_runtime"] and episode["task"] == "click_bell",
                "Bell mechanism measurements require scored original replay outcomes")
        saved = (receipt_path.parent / "prefix" / episode["trajectory"]).parent
        results.append(measure_episode(saved, episode, receipt["role"]))
    return {"schema":"wsp-scored-original-bell-hover-v1","scope":"observed development replays","episodes":results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    write_report(measure(args.capture), args.output)
