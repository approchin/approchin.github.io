#!/usr/bin/env python3
"""Locate the first left closing command in fixed-asset original bottle trials."""

import argparse
from collections import defaultdict
import hashlib
from pathlib import Path, PurePosixPath
import tarfile

import numpy as np

import collect_bottle_development as collection
import hammer_kinematics as fk
from measure_alarmclock import arms_from_urdf
from screen_bottle_development import (EVIDENCE_FILES, capture_root, characterize, jaw_geometry,
                                       load_frames, physical_series)
from summarize import read_object, require, write_report


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def observed_cases(evidence, snapshots):
    by_archive = defaultdict(list)
    for row in read_object(evidence)["episodes"]:
        if row["task"] == collection.TASK:
            by_archive[row["archive"]].append(row)
    require(sum(len(rows) for rows in by_archive.values()) == 8, "Expected the eight audited observed fixed-bottle scenes")
    for name, rows in by_archive.items():
        with tarfile.open(snapshots / name) as archive:
            for row in rows:
                parent = PurePosixPath(row["episode_directory"])
                raw = {part: archive.extractfile(str(parent / part)).read() for part in EVIDENCE_FILES}
                require({key: digest(data) for key, data in raw.items()} == row["artifact_sha256"],
                        "Original observed episode artifact differs")
                yield raw


def development_cases(work):
    receipt = read_object(work / "collection_receipt.json")
    require(receipt["complete"] is True and receipt["run_seed"] == collection.BLOCK
            and receipt["committed"] == collection.TARGET and receipt["task"] == collection.TASK,
            "Expected the complete fixed-bottle Development batch")
    root = work / collection.TASK / collection.TASK / "rollouts"
    cases = sorted(root.glob("*/episode.json"))
    require(len(cases) == collection.TARGET, "Development rollout roster differs")
    for path, row in zip(cases, receipt["scenes"]):
        raw = {part: (path.parent / part).read_bytes() for part in EVIDENCE_FILES}
        require(digest(raw["episode.json"]) == row["episode_sha256"], "Development episode artifact differs")
        yield raw


def marker(state, local):
    pose = fk.measured_pose(state["objects"]["bottle1"]["pose"])
    return (pose @ np.r_[local, 1.])[:3]


def first(mask):
    matching = np.flatnonzero(mask)
    return int(matching[0]) if len(matching) else None


def q1_first_three(states, actions, contact, local, arm):
    if len(states) <= 50:
        return []
    anchor = states[49]
    start_tcp = fk.measured_pose(anchor["tcp_world"]["left"])[:3, 3]
    start_marker = marker(anchor, local)
    rows = []
    for t in range(50, min(53, len(states))):
        measured = fk.measured_pose(states[t]["tcp_world"]["left"])[:3, 3]
        command = (arm.forward(np.asarray(actions[t]["action"][:6]))[0] @ arm.tcp_offset)[:3, 3]
        rows.append({"action": t, "left_tcp_target_displacement_from_q1_mm": ((command - start_tcp) * 1000).tolist(),
                     "left_tcp_measured_displacement_from_q1_mm": ((measured - start_tcp) * 1000).tolist(),
                     "left_tcp_tracking_residual_mm": float(np.linalg.norm(command - measured) * 1000),
                     "left_bottle_marker_displacement_from_q1_mm": ((marker(states[t], local) - start_marker) * 1000).tolist(),
                     "left_finger_bottle_contacts": int(contact[t, 0])})
    return rows


def measure(files, cohort, geometry, arm):
    episode, initial, states, actions, queries = load_frames(files)
    raw, applied, contact, table, fingers, points, distances = physical_series(initial, states, actions, geometry)
    has_q2 = any(q["chunk_index"] == 2 for q in queries)
    physical = characterize(raw, applied, contact, table, fingers, points, has_q2)
    labels = initial["actors"]["bottle1"]["local_reference_data"]
    marks = np.asarray(labels["contact_points_pose"])[:, :3, 3] * np.asarray(labels["scale"])
    require(len(marks) > 0 and np.allclose(marks, marks[0], atol=1e-7, rtol=0),
            "Expected one calibrated marked grasp origin")
    use = min(100, len(states))
    grip = raw[:use, 0]
    first_close = first((grip < .2) & np.r_[False, np.logical_or.accumulate(grip[:-1] > .8)])
    initial_state = initial["state"]
    initial_marker = marker(initial_state, marks[0])
    reference_axis = fk.measured_pose(initial_state["objects"]["bottle1"]["pose"])[:3, 1]

    def axis_change(state):
        axis = fk.measured_pose(state["objects"]["bottle1"]["pose"])[:3, 1]
        return float(np.degrees(np.arccos(np.clip(np.dot(reference_axis, axis), -1., 1.))))

    q0_states = states[:50]
    q0_angles = np.asarray([axis_change(state) for state in q0_states])
    q0_marker_drift = np.asarray([np.linalg.norm(marker(state, marks[0]) - initial_marker) * 1000
                                  for state in q0_states])
    q0_onset = {"first_left_finger_contact": first(contact[:50, 0] > 0),
                "first_dual_left_finger_contact": first(contact[:50, 0] > 1),
                "first_tilt_ge_10_deg": first(q0_angles >= 10),
                "first_marker_shift_ge_20_mm": first(q0_marker_drift >= 20),
                "tail_tilt_deg": float(q0_angles[-1]), "tail_marker_shift_mm": float(q0_marker_drift[-1])}
    result = {"cohort": cohort, "seed": episode["actual_seed"], "official_success": episode["official_success"],
              "q2_state": physical["q2_state"], "left_raw_first_close_after_open": first_close,
              "first_left_bilateral_before_q2": first(contact[:use, 0] >= 2),
              "left_bilateral_steps_before_q2": int(np.sum(contact[:use, 0] >= 2)),
              "right_bilateral_steps_before_q2": int(np.sum(contact[:use, 1] >= 2)),
              "q0_deviation": q0_onset, "q1_first_three_executed": q1_first_three(states, actions, contact, marks[0], arm),
              "source_sha256": {name: digest(data) for name, data in files.items()}}
    if first_close is None:
        return result
    q = first_close // 50
    prior = initial_state if first_close == 0 else states[first_close - 1]
    query_input = initial_state if q == 0 else states[q * 50 - 1]
    actual = fk.measured_pose(prior["tcp_world"]["left"])[:3, 3]
    target = (arm.forward(np.asarray(actions[first_close]["action"][:6]))[0] @ arm.tcp_offset)[:3, 3]
    live_marker = marker(prior, marks[0])
    input_marker = marker(query_input, marks[0])
    drift = np.asarray([np.linalg.norm(marker(s, marks[0]) - input_marker) * 1000
                        for s in states[q * 50:first_close]])
    deviation = first(drift >= 20)
    result.update({
        "close_query": q, "closing_grip": float(grip[first_close]),
        "left_contacts_when_close_issued": int(contact[first_close, 0]),
        "left_contacts_at_close_query_input": int(contact[q * 50 - 1, 0]) if q > 0 else None,
        "bottle_body_y_change_from_reset_at_query_input_deg": axis_change(query_input),
        "bottle_body_y_change_from_reset_before_close_deg": axis_change(prior),
        "first_marker_20mm_away_from_query_input_before_close": (q * 50 + deviation) if deviation is not None else None,
        "maximum_left_contacts_in_first_10_close_steps": int(np.max(contact[first_close:first_close + 10, 0])),
        "left_measured_tcp_minus_live_marker_mm": ((actual - live_marker) * 1000).tolist(),
        "left_commanded_tcp_minus_live_marker_mm": ((target - live_marker) * 1000).tolist(),
        "left_commanded_tcp_minus_query_marker_mm": ((target - input_marker) * 1000).tolist(),
        "left_marker_displacement_since_query_xyz_mm": ((live_marker - input_marker) * 1000).tolist(),
        "left_marker_drift_since_query_mm": float(np.linalg.norm(live_marker - input_marker) * 1000),
        "left_actual_tcp_to_marker_after_close_mm": float(distances[first_close, 3]),
    })
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("observed-evidence", "observed-snapshots", "development", "urdf", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), "Preserve the earlier physical analysis")
    geometry = jaw_geometry(args.urdf)
    arm = arms_from_urdf(args.urdf)["left"]
    old = observed_cases(args.observed_evidence, args.observed_snapshots)
    results = [measure(files, "observed_run31", geometry, arm) for files in old]
    with capture_root(args.development) as work:
        results.extend(measure(files, "independent_run34", geometry, arm) for files in development_cases(work))
    write_report({"schema": "wsp-fixed-bottle-first-left-close-v1", "scenes": results,
                  "time_origin": "Zero-based action index. Q2 is issued after completed action 99.",
                  "interpretation": "Original contact and commanded target offsets before Q2, for physical diagnosis only."},
                 args.output)


if __name__ == "__main__":
    main()
