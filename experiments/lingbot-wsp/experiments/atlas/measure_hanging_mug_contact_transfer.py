#!/usr/bin/env python3
"""Measure wrist-to-mug motion and the required XY correction in observed releases."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path, PurePosixPath
import tarfile

import numpy as np

import inspect_failure_candidates as atlas
from hammer_kinematics import measured_pose
from summarize import write_report


ACTION = 299
XY_LIMIT_MM = 20.0
Z_LIMIT_MM = 860.0


def geometry(state):
    mug = state["hanging_mug"]
    xy = np.asarray(mug["mug_minus_rack_midpoint_m"][:2]) * 1000
    world = np.asarray(mug["mug_point_world_m"]) * 1000
    return xy, world


def contact_window(states, sample):
    start = sample["first_rack_contact_after_airborne"]
    if start is None:
        return []
    opening = sample["right_opening_begins"]
    stop = min(len(states), ACTION + 1, opening if opening is not None else len(states))
    return [step for step in range(start, stop)
            if atlas.proxy(states[step], "right", "mug") and atlas.touches(states[step], "object/mug", "object/rack")]


def rigid_grasp_deviation(states, window):
    if not window:
        return None
    anchor = states[window[0]]
    initial = measured_pose(anchor["tcp_world"]["right"])
    _, initial_point = geometry(anchor)
    local_mm = initial[:3, :3].T @ (initial_point - initial[:3, 3] * 1000)
    residuals = []
    for step in window:
        state = states[step]
        wrist = measured_pose(state["tcp_world"]["right"])
        predicted = wrist[:3, :3] @ local_mm + wrist[:3, 3] * 1000
        _, measured = geometry(state)
        residuals.append(measured - predicted)
    deviation = [float(np.linalg.norm(residual)) for residual in residuals]
    return {"anchor_action": window[0], "samples": len(window), "last_action": window[-1],
            "max_mm": max(deviation), "at_last_mm": deviation[-1],
            "mug_minus_rigid_prediction_xyz_at_last_mm": residuals[-1].tolist(),
            "actual_mug_displacement_xyz_at_last_mm": (measured - initial_point).tolist(),
            "rigid_mug_displacement_xyz_at_last_mm": (predicted - initial_point).tolist()}


def measure(initial, states, sample):
    window = contact_window(states, sample)
    assert len(states) > ACTION
    xy, point = geometry(states[ACTION])
    fingers = atlas.proxy(states[ACTION], "right", "mug")
    y_ok, z_ok = abs(xy[1]) < XY_LIMIT_MM, point[2] > Z_LIMIT_MM
    eligible = ACTION in window and y_ok and z_ok and not sample["samples"]["before_q6"]["table_touch"]
    x_to_boundary = float(np.clip(xy[0], -XY_LIMIT_MM, XY_LIMIT_MM) - xy[0])
    return {
        "seed": sample["seed"], "official_success": sample["official_success"], "source_archive": sample["archive"],
        "at_action": ACTION, "mug_dx_mm": float(xy[0]), "mug_dy_mm": float(xy[1]),
        "mug_function_z_mm": float(point[2]), "right_hold_proxy": bool(fingers),
        "in_contact_window_before_opening": ACTION in window,
        "y_and_z_conditions_sampled": bool(y_ok and z_ok), "eligible_for_x_only_at_action": bool(eligible),
        "signed_x_distance_to_boundary_mm": x_to_boundary if eligible else None,
        "deviation_from_rigid_wrist_motion": rigid_grasp_deviation(states, window),
    }


def read_rows(index, report, directory):
    index_raw = index.read_bytes()
    atlas.check(hashlib.sha256(index_raw).hexdigest() == report["source_index_sha256"], "Wrong Atlas index")
    sources = {row["name"]: row for row in json.loads(index_raw)["archive_order"]}
    grouped = defaultdict(list)
    for row in report["episodes"]:
        grouped[row["archive"]].append(row)
    outputs = []
    for name, group in grouped.items():
        path = directory / name
        spec = sources[name]
        atlas.check(path.stat().st_size == spec["bytes"] and atlas.sha(path.read_bytes()) == spec["sha256"],
                    "Observed hanging-mug archive changed")
        with tarfile.open(path, "r:gz") as bundle:
            for row in group:
                folder = PurePosixPath(row["episode_member"]).parent
                raw = {name: bundle.extractfile(str(folder / name)).read()
                       for name in ("episode.json", "atlas.json", "physics.jsonl.gz")}
                atlas.check(all(atlas.sha(content) == row["artifact_sha256"][name] for name, content in raw.items()),
                            "Observed episode evidence changed")
                episode = json.loads(raw["episode.json"])
                record = json.loads(raw["atlas.json"])
                atlas.check(episode["official_success"] == row["official_success"] and episode["actual_seed"] == row["seed"],
                            "Mug source episode identity differs")
                outputs.append(atlas.analyze_physics(episode, record, raw["physics.jsonl.gz"],
                               lambda initial, states: measure(initial, states, row)))
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--release-phases", type=Path, required=True)
    parser.add_argument("--archive-root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.release_phases.read_bytes())
    rows = read_rows(args.index, report, args.archive_root or args.index.parent)
    atlas.check(len(rows) == 24 and all("official_success" in row for row in rows), "Incomplete physical measurements")
    basis, = [row for row in rows if row["seed"] == 3200024]
    shift = basis["signed_x_distance_to_boundary_mm"]
    atlas.check(shift is not None and shift > 0, "The proposed diagnostic anchor is outside its measured phase")
    controls = [row for row in rows if row["official_success"] and row["eligible_for_x_only_at_action"]
                and abs(row["mug_dx_mm"]) < XY_LIMIT_MM]
    missed = [row for row in rows if not row["official_success"] and row["eligible_for_x_only_at_action"]
              and abs(row["mug_dx_mm"]) >= XY_LIMIT_MM]
    write_report({
        "schema": "wsp-hanging-mug-observed-wrist-transfer-v1",
        "scope": "Observed original physics only. Boundary-shift arithmetic supplies a command target scale, not a new rollout.",
        "source_release_phases_sha256": atlas.sha(args.release_phases.read_bytes()),
        "source_atlas_index_sha256": report["source_index_sha256"],
        "target_action": ACTION, "basis_failure_seed": basis["seed"],
        "basis_positive_x_distance_to_boundary_mm": shift,
        "misses_eligible_for_x_only": len(missed),
        "qualified_controls_already_inside_x": len(controls),
        "qualified_controls_shifted_outside_x": sum(abs(row["mug_dx_mm"] + shift) >= XY_LIMIT_MM for row in controls),
        "episodes": sorted(rows, key=lambda row:row["seed"]),
    }, args.output)


if __name__ == "__main__":
    main()
