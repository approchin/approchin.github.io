#!/usr/bin/env python3
"""Measure the frozen click_alarmclock closure-window hypothesis in original randomized rollouts.

Read atlas snapshots, dedicated development tar files, or unpacked run directories.
All output goes to stdout. --json includes thresholds, margins, denominators and
source member names. Use the pinned ALOHA URDF with the --urdf option.
"""

import argparse
from collections import Counter, defaultdict
from copy import copy
import gzip
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import tarfile
import xml.etree.ElementTree as ET

import numpy as np

if __package__:
    from . import hammer_kinematics as fk, summarize as atlas
else:
    import hammer_kinematics as fk
    import summarize as atlas


TASK = "click_alarmclock"
TASK_SOURCE_SHA = "f69a1ad4f1b483ab0dd82d8bad872e12047ed8d898f1fa4058de9e382ddeef49"
SEEN = {3200000, 3200001, 3200003, 3200004}
HORIZON = 14
FINGER_MM = 1.
XY_MM = 20.
Z_LOW_MM, Z_HIGH_MM = 95., 105.
RISE_MM, TRACK_MM, LEVER_MM = 10., 3., 1.
CRITERIA = {
    "anchor": "First executed action end with both active finger joint coordinates at absolute value <=1 mm.",
    "eligibility": "No sampled finger-device contact up to and including anchor. Each abs(TCP XY minus button) <=20 mm. TCP Z above button lies in [95,105] mm.",
    "phenomenon": "Raw active-arm six-joint policy target FK Z(anchor+14) minus FK Z(anchor) >10 mm.",
    "tracking_check": "Maximum absolute drive-target FK minus measured TCP Z over all 15 samples <3 mm.",
    "rotation_check": "Absolute measured change in the vertical component of the flange-to-TCP lever <1 mm.",
    "q1": "Query index 1 starts at action 50. Its input state is measured at the end of action 49.",
    "strata": "Observed run_seed 31 and Development run_seed 32 are reported separately, subdivided by device asset and active arm and by physical closure at query 1.",
    "censoring": "Keep all official outcomes. Ineligible geometry, missing telemetry and endings before anchor+14 have separate denominators.",
    "contact": "Archived nonempty SAPIEN manifolds between either configured gripper and the alarm sampled at action ends. Official success is read from the evaluator.",
    "units": "Positions and finger joints are in mm. Rotations are in degrees. Positive threshold margins satisfy the rule. Inclusivity follows each rule above.",
}


def require(test, message):
    if not test:
        raise ValueError(message)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def rounded(values):
    array = np.asarray(values, dtype=float)
    require(np.isfinite(array).all(), "nonfinite physical measurement")
    return np.round(array, 6).tolist()


def arms_from_urdf(path):
    # RightArm verifies the URDF SHA. Both named kinematic chains use the same
    # calibrated base and 0.12 m TCP offset. Validate each against recorded TCPs.
    right = fk.RightArm(path)
    left = copy(right)
    by_child = {j.find("child").get("link"): j for j in ET.fromstring(path.read_bytes()).findall("joint")}
    chain, link = [], "fl_link6"
    while link in by_child:
        j = by_child[link]
        origin = j.find("origin")
        xyz = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
        roll, pitch, yaw = np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
        rot = fk.rotation(np.eye(3)[2], yaw) @ fk.rotation(np.eye(3)[1], pitch) @ fk.rotation(np.eye(3)[0], roll)
        axis = None
        if j.get("type") != "fixed":
            require(j.get("type") == "revolute", "unexpected left arm joint type")
            axis = np.fromstring(j.find("axis").get("xyz"), sep=" ")
        chain.append((j.get("name"), fk.transform(rot, xyz), axis, None))
        link = j.find("parent").get("link")
    left.chain = chain[::-1]
    require(link == "footprint" and [n for n, _, a, _ in left.chain if a is not None] ==
            [f"fl_joint{i}" for i in range(1, 7)], "unexpected left arm chain")
    return {"left": left, "right": right}


def check_protocol(p, episode):
    block = episode["run_seed"]
    expected = {"checkpoint": atlas.EXPECTED_PROTOCOL["checkpoint"], "base_sha256": atlas.CHECKPOINT_SHA,
                "robotwin_git": atlas.ROBOTWIN_REVISION, "lingbot_git": atlas.LINGBOT_REVISION,
                "task_setting": "demo_randomized", "instruction_type": "unseen", "policy_action_chunk_size": 50,
                "run_seed": block, "initial_candidate_seed": (block + 1) * 100_000}
    require(all(p.get(k) == v for k, v in expected.items()), "different randomized original protocol")
    require(p["arm"]["variant"] == "original" and p["arm"]["model_sha256"] == atlas.CHECKPOINT_SHA
            and p["robotwin_file_sha256"]["task_config/demo_randomized.yml"] == atlas.RANDOMIZED_CONFIG_SHA
            and p["robotwin_file_sha256"][f"envs/{TASK}.py"] == TASK_SOURCE_SHA,
            "checkpoint, task source or randomized config mismatch")
    require(episode["setting"] == "demo_randomized" and episode["instruction_type"] == "unseen" and
            type(episode["official_success"]) is bool and episode["actual_seed"] // 100_000 - 1 == block,
            "invalid episode identity")


def cohort(ep):
    if ep["run_seed"] == 31 and ep["actual_seed"] in SEEN:
        return "seen_screening"
    if ep["run_seed"] == 32:
        return "new_development"
    return "other_seed_block"


def inputs(path):
    """Read just this task's episode files. Do not extract or modify an archive."""
    packages, protocols, manifest = defaultdict(dict), {}, None

    def accept(name, read):
        nonlocal manifest
        if name.name == "snapshot_manifest.json":
            manifest = json.loads(read())
        elif name.name == "run.json":
            p = json.loads(read())["protocol"]
            if TASK in p["tasks"]:
                protocols[name.parent] = p
        elif (name.parent.parent.name == "rollouts" and name.parent.parent.parent.name == TASK and
              name.name in {"episode.json", "trajectory.jsonl", "physics.jsonl.gz", "atlas.json"}):
            require(name.name not in packages[name.parent], f"duplicate member {name}")
            packages[name.parent][name.name] = read()

    if path.is_dir():
        for entry in path.rglob("run.json"):
            accept(PurePosixPath(entry.relative_to(path).as_posix()), entry.read_bytes)
        for ep in path.rglob("episode.json"):
            for entry in ep.parent.iterdir():
                if entry.is_file():
                    accept(PurePosixPath(entry.relative_to(path).as_posix()), entry.read_bytes)
    else:
        with tarfile.open(path, "r|*") as bundle:
            for member in bundle:
                if member.isfile():
                    accept(PurePosixPath(member.name), lambda: bundle.extractfile(member).read())
    items = []
    for prefix, raw in packages.items():
        require("episode.json" in raw, f"uncommitted episode directory {prefix}")
        ep = json.loads(raw["episode.json"])
        require(ep["task"] == TASK, f"wrong archived task in {prefix}")
        owner = next((p for p in [prefix, *prefix.parents] if p in protocols), None)
        require(owner is not None, f"missing parent run.json for {prefix}")
        check_protocol(protocols[owner], ep)
        if manifest:
            slot = f"{TASK}/{ep['episode_index']:03d}"
            receipt = manifest["committed"][slot]
            require(slot in manifest["includes"] and receipt["sha256"] == digest(raw["episode.json"]) and
                    receipt["path"] == str(prefix / "episode.json"), f"bad snapshot receipt for {prefix}")
        items.append((prefix, raw, ep))
    return items


def alarm_contacts(state, body, fingers):
    return [p for row in state["contacts"] if body in row[:2] and fingers.intersection(row[:2]) for p in row[3]]


def analyze(row, raw, arms):
    ep = json.loads(raw["episode.json"])
    if "atlas.json" in raw:
        meta = json.loads(raw["atlas.json"])
        require(all(meta[k] == ep[k] for k in atlas.EPISODE_IDENTITY), "atlas identity mismatch")
        if "physics.jsonl.gz" in raw:
            require(digest(raw["physics.jsonl.gz"]) == meta["telemetry"]["sha256"], "physics SHA mismatch")
        if meta["telemetry"]["status"] != "complete":
            row["exclusions"].append("telemetry_incomplete")
            return
    missing = [n for n in ("physics.jsonl.gz", "trajectory.jsonl") if n not in raw]
    if missing:
        row["exclusions"].extend(f"missing_{n}" for n in missing)
        return
    with gzip.GzipFile(fileobj=io.BytesIO(raw["physics.jsonl.gz"])) as stream:
        header = json.loads(next(stream))
        rows = [json.loads(line) for line in stream]
    require(header["event"] == "initial", "missing reset state")
    samples = [r["state"] for r in rows if r["event"] == "executed_action"]
    trajectory = [json.loads(line) for line in raw["trajectory.jsonl"].splitlines()]
    actions = [r for r in trajectory if r["event"] == "executed_action"]
    expected = list(range(ep["timesteps"]))
    require([r["timestep"] for r in actions] == expected, "missing policy action sequence")
    if [s.get("action_index") for s in samples] != expected or any(s.get("missing") for s in samples):
        row["exclusions"].append("telemetry_incomplete")
        return
    require([r.get("timestep") for r in rows] == expected and expected, "physics/action index mismatch")
    initial = header["state"]
    ref = initial["task_reference"]
    side = ref["closed_command_side"]
    require(ref["actor"] == "alarm" and ref["contact_point_id"] == 0 and ref["half_widths_m"] == [.03]*3
            and side == ("left" if initial["state"]["objects"]["alarm"]["pose"][0] < 0 else "right"),
            "incompatible alarm button reference")
    arm, offset = arms[side], 0 if side == "left" else 7
    asset = ep["scene_parameters"]["{A}"]
    model = initial["scene_randomization"]["model_fields_after_reset"]["alarmclock_id"]
    require(asset == f"046_alarm-clock/base{model}" and side == ep["scene_parameters"]["{a}"], "arm/asset mismatch")
    row.update(asset=asset, side=side)
    target = np.asarray(ref["center_world_m"])
    measured = np.array([fk.measured_pose(s["tcp_world"][side]) for s in samples])
    relative = (measured[:, :3, 3] - target) * 1000
    q = np.array([r["actual_joint_state_after"][offset:offset+6] for r in actions])
    flanges = np.asarray([arm.forward(v)[0] for v in q])
    real_fk = flanges @ arm.tcp_offset
    poserror = float(np.max(np.linalg.norm(real_fk[:, :3, 3]-measured[:, :3, 3], axis=1))) * 1000
    roterror = float(np.rad2deg(max(fk.rotation_error(x[:3, :3], y[:3, :3]) for x, y in zip(real_fk, measured))))
    row["fk_validation"] = {"samples": len(samples), "max_mm": rounded(poserror), "max_degrees": rounded(roterror)}
    # Same positional (2 mm) and angular (0.01 rad) calibration check as hammer_kinematics.compute.
    if poserror > 2 or roterror > np.rad2deg(.01):
        row["exclusions"].append("urdf_fk_does_not_match_measured_tcp")
        return
    fingers = np.array([s["grippers"][side]["finger_qpos"] for s in samples])*1000
    require(fingers.shape == (len(samples), 2), "expected two measured finger joints")
    closed = (np.abs(fingers) <= FINGER_MM).all(axis=1)
    command = np.array([s["grippers"][side]["command"] for s in samples])
    finger_labels = {v for g in initial["grippers"].values() for v in g["driven_contact_bodies"]+g["fixed_contact_bodies"]}
    body = initial["actors"]["alarm"]["body"]
    contacts = [alarm_contacts(s, body, finger_labels) for s in samples]
    initial_contact = alarm_contacts(initial["state"], body, finger_labels)
    best = None
    first_button = None
    for i, points in enumerate(contacts):
        for p in points:
            delta = (np.asarray(p) - target)*1000
            margin = float(min(30. - np.abs(delta)))
            if best is None or margin > best["margin_mm"]:
                best = {"action": i, "finger_minus_button_mm": rounded(delta), "margin_mm": margin}
            if margin > 0 and command[i] < .2 and first_button is None:
                first_button = i
    row["contacts"] = {"initial_reset_contact": bool(initial_contact),
                       "sampled_contact_actions": sum(bool(p) for p in contacts),
                       "first_sampled_alarm_contact": next((i for i, p in enumerate(contacts) if p), None),
                       "first_in_button_with_required_command": first_button, "best_button_contact": best}
    q1 = next((r for r in trajectory if r["event"] == "paired_query" and r["chunk_index"] == 1), None)
    if q1:
        require(q1["timestep"] == 50 and len(samples) > 50, "q1 executed-action index mismatch")
        row["q1"] = {"input_after_action": 49, "physically_closed_at_input": bool(closed[49]),
                     "finger_qpos_mm": rounded(fingers[49]), "normalized_command": float(command[49]),
                     "tcp_minus_button_mm": rounded(relative[49]),
                     "tcp_quaternion_wxyz": samples[49]["tcp_world"][side][3:],
                     "earlier_alarm_contact": bool(initial_contact) or any(contacts[:50]),
                     "input_sha256": q1.get("input_sha256"), "noise_sha256": q1.get("noise", {}).get("sha256")}
    where = np.flatnonzero(closed)
    if not len(where):
        row["exclusions"].append("never_observed_both_fingers_closed")
        return
    t = int(where[0])
    if q1:
        row["q1"]["completed_actions_since_first_closure"] = 49-t if t <= 49 else None
    dx, dy, dz = relative[t]
    m = {"finger_abs_le_1_mm": rounded(FINGER_MM - np.abs(fingers[t])),
         "x_abs_le_20_mm": XY_MM - abs(dx), "y_abs_le_20_mm": XY_MM - abs(dy),
         "z_ge_95_mm": dz-Z_LOW_MM, "z_le_105_mm": Z_HIGH_MM-dz}
    previous = int(bool(initial_contact)) + sum(bool(p) for p in contacts[:t+1])
    row["anchor"] = {"action": t, "end_action": t+HORIZON, "query_index": t//50,
                     "finger_qpos_mm": rounded(fingers[t]), "normalized_command": float(command[t]),
                     "tcp_minus_button_mm": rounded(relative[t]), "tcp_quaternion_wxyz": samples[t]["tcp_world"][side][3:],
                     "contacts_through_anchor_including_reset": previous,
                     "threshold_margins_mm": {k: rounded(v) for k, v in m.items()}}
    if previous:
        row["exclusions"].append("finger_contact_by_anchor")
    for key in ("x_abs_le_20_mm", "y_abs_le_20_mm", "z_ge_95_mm", "z_le_105_mm"):
        if m[key] < 0:
            row["exclusions"].append(key + "_failed")
    row["anchor_eligible"] = not row["exclusions"]
    if t+HORIZON >= len(samples):
        row["exclusions"].append("episode_ended_before_anchor_plus_14")
        return
    end = t+HORIZON
    sl = slice(t, end+1)
    positions = {}
    for key in ("action", "state_after"):
        positions[key] = np.asarray([(arm.forward(r[key][offset:offset+6])[0] @ arm.tcp_offset)[:3, 3]
                                     for r in actions[sl]])*1000
    original = positions["action"]
    drive = positions["state_after"]
    actual = measured[sl, :3, 3]*1000
    raw_delta, drive_delta, actual_delta = [p[-1]-p[0] for p in (original, drive, actual)]
    track = np.max(np.abs(drive-actual), axis=0)
    raw_drive = np.max(np.abs(original-drive), axis=0)
    lever = np.diff((real_fk[[t, end], 2, 3]-flanges[[t, end], 2, 3])*1000)[0]
    row["window"] = {
        "from_action": t, "through_action": end, "number_of_transitions": HORIZON,
        "raw_policy_fk_delta_xyz_mm": rounded(raw_delta), "drive_target_fk_delta_xyz_mm": rounded(drive_delta),
        "measured_tcp_delta_xyz_mm": rounded(actual_delta), "max_abs_drive_minus_tcp_xyz_mm": rounded(track),
        "max_abs_policy_minus_drive_xyz_mm": rounded(raw_drive), "rotation_lever_delta_z_mm": rounded(lever),
        "wrist_angle_change_degrees": rounded(np.rad2deg(fk.rotation_error(measured[t, :3, :3], measured[end, :3, :3]))),
        "finger_alarm_contact_actions": sum(bool(p) for p in contacts[sl]), "terminal_tcp_minus_button_mm": rounded(relative[end]),
        "threshold_margins_mm": {"raw_rise_gt_10": rounded(raw_delta[2]-RISE_MM),
                                 "tracking_z_lt_3": rounded(TRACK_MM-track[2]),
                                 "orientation_lever_abs_z_lt_1": rounded(LEVER_MM-abs(lever))},
        "raw_rise_over_10mm": bool(raw_delta[2] > RISE_MM),
        "tracking_z_under_3mm": bool(track[2] < TRACK_MM), "lever_abs_z_under_1mm": bool(abs(lever) < LEVER_MM)}
    row["eligible"] = row["anchor_eligible"]


def counts(rows):
    eligible = [r for r in rows if r["eligible"]]
    return {"episodes": len(rows), "official_successes": sum(r["official_success"] for r in rows),
            "official_failures": sum(not r["official_success"] for r in rows),
            "anchor_eligible": sum(r["anchor_eligible"] for r in rows), "eligible_observed_windows": len(eligible),
            "excluded_or_censored": len(rows)-len(eligible),
            "exclusion_reasons_nonexclusive": dict(Counter(e for r in rows for e in r["exclusions"])),
            "among_eligible": {label: {"denominator": len(rr), "raw_rise_positive": sum(r["window"]["raw_rise_over_10mm"] for r in rr),
                                      "raw_rise_negative": sum(not r["window"]["raw_rise_over_10mm"] for r in rr),
                                      "both_quality_checks_pass": sum(r["window"]["tracking_z_under_3mm"] and
                                                                      r["window"]["lever_abs_z_under_1mm"] for r in rr)}
                               for label, rr in (("official_success", [r for r in eligible if r["official_success"]]),
                                                 ("official_failure", [r for r in eligible if not r["official_success"]]))}}


def report(paths, urdf):
    arms = arms_from_urdf(urdf)
    records, scans = {}, []
    for path in paths:
        rows = inputs(path)
        duplicates = 0
        for prefix, raw, ep in rows:
            key = (ep["run_seed"], ep["actual_seed"])
            hashes = {k: digest(raw[k]) for k in ("episode.json", "physics.jsonl.gz", "trajectory.jsonl") if k in raw}
            if key in records:
                require(records[key]["artifact_sha256"] == hashes, f"conflicting duplicates for {key}")
                duplicates += 1
                continue
            row = {"cohort": cohort(ep), "run_seed": key[0], "actual_seed": key[1], "official_success": ep["official_success"],
                   "steps": ep["timesteps"], "asset": ep["scene_parameters"].get("{A}"), "side": ep["scene_parameters"].get("{a}"),
                   "source": str(path), "episode_directory": str(prefix), "artifact_sha256": hashes,
                   "anchor": None, "window": None, "q1": None, "anchor_eligible": False, "eligible": False,
                   "exclusions": []}
            analyze(row, raw, arms)
            records[key] = row
        scans.append({"source": str(path), "alarm_episodes": len(rows), "duplicates": duplicates})
    cases = [r for _, r in sorted(records.items())]
    groups = defaultdict(list)
    for r in cases:
        base = (r["cohort"],)
        device_arm = (*base, str(r["asset"]), str(r["side"]))
        phase = "q1_unavailable" if r["q1"] is None else (
            "q1_physically_closed" if r["q1"]["physically_closed_at_input"] else "q1_not_physically_closed")
        for group in (base, device_arm, (*device_arm, phase)):
            groups[group].append(r)
    return {"schema": "lingbot-alarm-closure-window-v1", "criteria": CRITERIA, "protocol_source_sha256": digest(Path(__file__).read_bytes()),
            "urdf_sha256": fk.URDF_SHA256, "archives": scans,
            "groups": [{"stratum": list(k), **counts(v)} for k, v in sorted(groups.items())], "episodes": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", type=Path, required=True)
    parser.add_argument("sources", nargs="+", type=Path)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    data = report(args.sources, args.urdf)
    if args.json:
        print(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2))
        return
    print("cohort\tseed\tasset\tarm\tofficial_success\teligible\tq1_closed\tanchor\traw_delta_z_mm\texclusions")
    for r in data["episodes"]:
        print(r["cohort"], r["actual_seed"], r["asset"], r["side"], r["official_success"], r["eligible"],
              r["q1"]["physically_closed_at_input"] if r["q1"] else None,
              r["anchor"]["action"] if r["anchor"] else None,
              r["window"]["raw_policy_fk_delta_xyz_mm"][2] if r["window"] else None, ",".join(r["exclusions"]), sep="\t")
    for g in data["groups"]:
        print(" / ".join(g["stratum"]), json.dumps({k:v for k,v in g.items() if k != "stratum"}, sort_keys=True), sep="\t")


if __name__ == "__main__":
    main()
