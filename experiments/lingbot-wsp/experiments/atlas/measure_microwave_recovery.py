#!/usr/bin/env python3
"""Inspect microwave handle contact, finger closure, and subsequent original-policy commands.

Read official Randomized baseline snapshots or dedicated run_seed 33 development .tgz files. --json prints per-episode
measurements and action indices. The episode outcome comes from the official
evaluator. The closure episode is an exploratory diagnostic from the 259-case
screen, sampled at action ends. All output goes to stdout.
"""

import argparse
from collections import defaultdict
import gzip
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import tarfile

import numpy as np

if __package__:
    from . import hammer_kinematics as fk, measure_alarmclock as robot, summarize as atlas
else:
    import hammer_kinematics as fk
    import measure_alarmclock as robot
    import summarize as atlas


TASK = "open_microwave"
TASK_SHA = "ad679b7753fc50487ba8034570e3b94aa7bfc84756048b94580fa3d2516a1bd0"
DEV_SEED = 33
DEV_TAG = "low_angle_lost_traction_development"
ANGLE_LOW, ANGLE_HIGH = .10, .70
OPEN, CLOSE = .8, .2
QUERY_LENGTH, PROGRESS_STEPS, PROGRESS_RAD = 50, 50, .05
EVIDENCE_FILES = {"episode.json", "atlas.json", "physics.jsonl.gz", "trajectory.jsonl"}


def first(condition):
    indices = np.flatnonzero(condition)
    return int(indices[0]) if len(indices) else None


def angle_band(q):
    if q < ANGLE_LOW:
        return "low_lt_0p10"
    if q > ANGLE_HIGH:
        return "high_gt_0p70"
    return "middle_0p10_to_0p70_inclusive"


def response_window(anchor, queries, raw_grip, count, cmd, q):
    """The next two issued queries, then a separate contact-associated follow-up."""
    idx = np.arange(len(q))
    upcoming = [r for r in queries if r["timestep"] > anchor][:2]
    opened = first((idx > anchor) & (raw_grip > OPEN))
    windows = []
    for query in upcoming:
        start = query["timestep"]
        stop = min(start+QUERY_LENGTH, len(q))
        hit = first(raw_grip[start:stop] > OPEN)
        windows.append({"index": query["chunk_index"], "start": start, "last_executed_action": stop-1,
                        "executed_actions": stop-start, "maximum_raw_opening_command": float(max(raw_grip[start:stop])),
                        "first_raw_open_command": None if hit is None else start+hit})
    n = sum(w["executed_actions"] for w in windows)
    complete = n == 2*QUERY_LENGTH
    hit = next((w["first_raw_open_command"] for w in windows if w["first_raw_open_command"] is not None), None)
    status = "complete" if complete else ("no_query_after_anchor" if not windows else "episode_ended_before_window_complete")
    result = {"angle_band": angle_band(q[anchor]), "queries": windows, "query_window_status": status,
              "observed_query_actions": n, "first_open_command_in_window": hit,
              "open_command_in_two_queries": True if hit is not None else (False if complete else None),
              "first_open_after_anchor": opened, "within_window_recontact_with_close": False if complete else None,
              "contact_followup_status": "no_open_observed_before_episode_end",
              "contact_break_action": None, "recontact_action": None, "recontact_with_close_action": None,
              "contact_progress_50": None}
    if opened is None:
        return result
    # Require a sampled contact-free instant after opening. A persisting pair
    # on the same link cannot count as a new contact.
    off = first((idx >= opened) & (count == 0))
    result["contact_break_action"] = off
    if off is None:
        result["contact_followup_status"] = "no_contact_free_sample_after_open_before_episode_end"
        return result
    result["recontact_action"] = first((idx > off) & (count >= 2))
    engaged = first((idx > off) & (count >= 2) & (cmd < CLOSE))
    result["recontact_with_close_action"] = engaged
    if engaged is None:
        result["contact_followup_status"] = "no_bilateral_contact_with_close_before_episode_end"
        return result
    if windows and windows[0]["start"] <= engaged <= windows[-1]["last_executed_action"]:
        result["within_window_recontact_with_close"] = True
    # Follow the first continuous bilateral/command-closed bout, up to 50
    # actual transitions. Stop when the bout ends even if the door coasts.
    last_allowed = min(engaged+PROGRESS_STEPS, len(q)-1)
    loss = first((idx > engaged) & (idx <= last_allowed) & ((count < 2) | (cmd >= CLOSE)))
    end = last_allowed if loss is None else loss-1
    delta = q[engaged:end+1] - q[engaged]
    k = int(np.argmax(delta))
    onset = first(delta >= PROGRESS_RAD)
    follow_status = ("contact_bout_ended" if loss is not None else
                     "complete_50" if end == engaged+PROGRESS_STEPS else "episode_ended_before_50")
    result["contact_followup_status"] = "recontact_with_close_observed"
    result["contact_progress_50"] = {
        "status": follow_status, "start": engaged, "last_action_with_contact": end,
        "observed_transitions": end-engaged, "first_contact_or_close_loss": loss,
        "joint0_at_start_rad": float(q[engaged]), "joint0_at_last_action_rad": float(q[end]),
        "net_joint0_change_rad": float(delta[-1]), "peak_joint0_change_rad": float(delta[k]),
        "peak_action": engaged+k, "first_action_up_0p05_rad": None if onset is None else engaged+onset,
        "up_0p05_rad_during_bout": True if onset is not None else (
            None if follow_status == "episode_ended_before_50" else False)}
    return result


def read_snapshots(paths):
    cases = {}
    for path in paths:
        packages = defaultdict(dict)
        manifest = None
        protocols, servers = {}, {}
        with tarfile.open(path, "r|*") as stream:
            for member in stream:
                if not member.isfile():
                    continue
                name = PurePosixPath(member.name)
                if name.as_posix() == "snapshot_manifest.json":
                    manifest = json.load(stream.extractfile(member))
                elif name.name in {"run.json", "server-source.json"} and name.parent.name == TASK:
                    if name.name == "run.json":
                        protocols[name.parent] = json.load(stream.extractfile(member))["protocol"]
                    else:
                        servers[name.parent] = json.load(stream.extractfile(member))
                elif (name.parent.parent.name == "rollouts" and name.parent.parent.parent.name == TASK
                      and name.name in EVIDENCE_FILES):
                    robot.require(name.name not in packages[name.parent], f"duplicate evidence member {name}")
                    packages[name.parent][name.name] = stream.extractfile(member).read()
        for directory, raw in packages.items():
            owner = directory.parents[2]
            robot.require(raw.keys() == EVIDENCE_FILES and owner in protocols, f"missing committed evidence or protocol for {directory}")
            protocol = protocols[owner]
            seed = atlas.RUN_SEED if manifest is not None else DEV_SEED
            expected = {**atlas.EXPECTED_PROTOCOL, "run_seed": seed,
                        "initial_candidate_seed": (seed+1)*atlas.SEED_BLOCK_SIZE}
            ep = json.loads(raw["episode.json"])
            slot = f"{TASK}/{ep['episode_index']:03d}"
            robot.require(all(protocol.get(k) == v for k, v in expected.items()) and
                          protocol["arm"]["variant"] == "original" and protocol["arm"]["model_sha256"] == atlas.CHECKPOINT_SHA
                          and protocol["robotwin_file_sha256"][f"envs/{TASK}.py"] == TASK_SHA
                          and protocol["robotwin_file_sha256"]["task_config/demo_randomized.yml"] == atlas.RANDOMIZED_CONFIG_SHA,
                          "different original policy or randomized task protocol")
            sha = {k: hashlib.sha256(v).hexdigest() for k, v in raw.items()}
            robot.require(ep["task"] == TASK and type(ep["official_success"]) is bool and ep["run_seed"] == seed
                          and ep["actual_seed"] // atlas.SEED_BLOCK_SIZE - 1 == seed and ep["setting"] == "demo_randomized"
                          and ep["instruction_type"] == "unseen", f"wrong episode identity for {slot}")
            if manifest is not None:
                robot.require(owner.parts == ("runs", TASK) and not protocol.get("specialty_diagnostic")
                              and slot in manifest["includes"], f"not a baseline snapshot member {slot}")
                receipt = manifest["committed"][slot]
                robot.require(receipt["path"] == str(directory / "episode.json") and receipt["sha256"] == sha["episode.json"]
                              and ep["actual_seed"] == receipt["actual_seed"] and ep["official_success"] == receipt["official_success"],
                              f"episode receipt mismatch for {slot}")
            else:
                server = servers.get(owner, {})
                robot.require(owner == PurePosixPath(TASK) and protocol["tasks"] == [TASK] and protocol.get("specialty_diagnostic") == DEV_TAG
                              and server.get("variant") == "original" and server.get("model_sha256") == atlas.CHECKPOINT_SHA
                              and server.get("lingbot_commit") == atlas.LINGBOT_REVISION
                              and server.get("config_sha256") == atlas.MODEL_CONFIG_HASHES,
                              "dedicated development capture needs its matching original server source and tag")
            meta = json.loads(raw["atlas.json"])
            robot.require(meta["telemetry"]["sha256"] == sha["physics.jsonl.gz"] and
                          all(meta[k] == ep[k] for k in atlas.EPISODE_IDENTITY), f"physics receipt mismatch for {slot}")
            key = ep["actual_seed"]
            if key in cases:
                robot.require(cases[key][0] == sha, f"conflicting duplicate {key}")
                continue
            cases[key] = (sha, ep, raw, meta, str(path), str(directory))
    return cases


def inspect(case, arm):
    sha, ep, raw, meta, source, directory = case
    out = {"seed": ep["actual_seed"], "official_success": ep["official_success"], "steps": ep["timesteps"],
           "asset": ep["scene_parameters"]["{A}"], "arm": ep["scene_parameters"]["{a}"],
           "source": source, "episode_directory": directory, "artifact_sha256": sha, "run_seed": ep["run_seed"],
           "cohort": "original_baseline_screening" if ep["run_seed"] == atlas.RUN_SEED else "independent_development",
           "termination_reason": meta.get("termination_reason"), "prospective_response": None}
    if meta["telemetry"]["status"] != "complete":
        return {**out, "status": "incomplete_physics", "response_eligibility": "missing_physics"}
    with gzip.GzipFile(fileobj=io.BytesIO(raw["physics.jsonl.gz"])) as f:
        head = json.loads(next(f))
        rows = list(map(json.loads, f))
    initial = head["state"]
    s = [r["state"] for r in rows]
    trace = list(map(json.loads, raw["trajectory.jsonl"].splitlines()))
    actions = [r for r in trace if r["event"] == "executed_action"]
    queries = [r for r in trace if r["event"] == "paired_query"]
    index = np.arange(len(s))
    robot.require([(r["chunk_index"], r["timestep"]) for r in queries] ==
                  list(enumerate(range(0, len(s), QUERY_LENGTH))), "query/action cadence mismatch")
    robot.require(head["event"] == "initial" and initial == meta["telemetry"]["initial"] and out["arm"] == "left"
                  and len(s) == len(actions) == ep["timesteps"] and all(
                      r["event"] == "executed_action" and not z.get("missing") and
                      r["timestep"] == z["action_index"] == a["timestep"] == k
                      for k, (r, z, a) in enumerate(zip(rows, s, actions))), "incomplete or mismatched physical sample")
    actor = initial["actors"]["microwave"]
    config = actor["local_reference_data"]
    contact0 = config["contact_points"][0]
    label = actor["links"][contact0["base"]]
    local = np.array(contact0["matrix"])[:3, 3] * config["scale"]
    handle = np.array([(fk.measured_pose(z["objects"]["microwave"]["links"][contact0["base"]]) @ np.r_[local, 1])[:3] for z in s])
    tcp = np.array([z["tcp_world"]["left"][:3] for z in s])
    actual = np.array([(arm.forward(a["actual_joint_state_after"][:6])[0] @ arm.tcp_offset)[:3, 3] for a in actions])
    fk_error = np.max(np.linalg.norm(actual - tcp, axis=1))*1000
    robot.require(fk_error <= 2, "official robot and recorded TCP differ by over 2 mm")
    raw_tcp = np.array([(arm.forward(a["action"][:6])[0] @ arm.tcp_offset)[:3, 3] for a in actions])
    raw_grip = np.array([a["action"][6] for a in actions])
    cmd = np.array([z["grippers"]["left"]["command"] for z in s])
    fingers = np.array([z["grippers"]["left"]["finger_qpos"] for z in s])*1000
    closed = np.max(np.abs(fingers), axis=1) <= 1.
    jaw_labels = set(initial["grippers"]["left"]["driven_contact_bodies"])
    count = np.array([len({v for r in z["contacts"] if label in r[:2] and r[2] > 0
                           for v in r[:2] if v in jaw_labels}) for z in s])
    q = np.array([z["objects"]["microwave"]["qpos"][0] for z in s])
    t2 = first(count >= 2)
    anchor = first((index > t2) & closed & (cmd < .2)) if t2 is not None else None
    out.update(status="measured", handle_reference_link=label, joint_threshold_rad=initial["task_reference"]["threshold"],
               joint_peak_rad=float(max(q)), joint_peak_action=int(np.argmax(q)), joint_terminal_rad=float(q[-1]),
               first_two_fingers_on_reference_link=t2, first_applied_close_command=first(cmd < .2),
               max_fk_error_mm=robot.rounded(fk_error), closure=None)
    if len(s) > 99:
        out["raw_policy_tcp_delta_49_to_99_mm"] = robot.rounded((raw_tcp[99]-raw_tcp[49])*1000)
    if anchor is None:
        out["response_eligibility"] = "no_qualifying_closure_before_episode_end"
        return out
    out["response_eligibility"] = "qualifying_closure"
    out["prospective_response"] = response_window(anchor, queries, raw_grip, count, cmd, q)
    reopened = first((index > anchor) & (raw_grip > .8))
    recontact = first((index > reopened) & (count >= 2)) if reopened is not None else None
    reclosed = first((index > reopened) & (count >= 2) & (cmd < .2)) if reopened is not None else None
    next_q = next((r for r in queries if r["timestep"] > anchor), None)
    entry = {"action": anchor, "measured_finger_qpos_mm": robot.rounded(fingers[anchor]),
             "driven_fingers_on_handle_link": int(count[anchor]), "joint0_rad": float(q[anchor]),
             "prior_max_joint0_rad": float(max(q[:anchor+1])), "continuous_closed_samples": int(
                 next((j for j, v in enumerate(closed[anchor:]) if not v), len(s)-anchor)),
             "tcp_minus_reference0_world_mm": robot.rounded((tcp[anchor]-handle[anchor])*1000),
             "max_subsequent_raw_gripper_command": float(max(raw_grip[anchor:])),
             "first_raw_command_over_0p2": first((index > anchor) & (raw_grip > .2)),
             "first_raw_command_over_0p8": reopened, "first_bilateral_recontact_after_open": recontact,
             "first_bilateral_recontact_with_close_command": reclosed,
             "joint0_at_recontact_with_close_rad": float(q[reclosed]) if reclosed is not None else None}
    if anchor+50 < len(s):
        end = anchor+50
        entry["after_50_actions"] = {"action": end, "joint0_rad": float(q[end]),
            "measured_tcp_minus_handle_delta_world_mm": robot.rounded(((tcp[end]-handle[end])-(tcp[anchor]-handle[anchor]))*1000),
            "raw_policy_tcp_delta_world_mm": robot.rounded((raw_tcp[end]-raw_tcp[anchor])*1000)}
    if reclosed is not None:
        # The expert fallback grasps at annotated contact point 1. Distances
        # describe a TCP location; they do not assert exact contact with a point.
        ref1 = config["contact_points"][1]
        local1 = np.array(ref1["matrix"])[:3, 3] * config["scale"]
        entry["tcp_distances_to_grasp_references_mm"] = {}
        for label_pt, t in (("first_open", reopened), ("bilateral_recontact_with_close", reclosed)):
            frame = fk.measured_pose(s[t]["objects"]["microwave"]["links"][ref1["base"]])
            world1 = (frame @ np.r_[local1, 1])[:3]
            entry["tcp_distances_to_grasp_references_mm"][label_pt] = robot.rounded(
                np.array([np.linalg.norm(tcp[t] - handle[t]), np.linalg.norm(tcp[t] - world1)])*1000)
    if next_q:
        t = next_q["timestep"]
        command = raw_grip[t:t+50]
        entry["next_query"] = {"index": next_q["chunk_index"], "starts_at_action": t, "executed_tokens": len(command),
                              "raw_gripper_commands": command.tolist(), "first_input_hashes": next_q["input_sha256"],
                              "noise_seed": next_q["noise"]["seed"], "noise_sha256": next_q["noise"]["sha256"]}
    out["closure"] = entry
    return out


def summarize_groups(cases):
    groups = defaultdict(list)
    for case in cases:
        band = (case["prospective_response"] or {}).get("angle_band", case["response_eligibility"])
        for expected in ("low_lt_0p10", "middle_0p10_to_0p70_inclusive", "high_gt_0p70"):
            groups.setdefault((case["cohort"], expected), [])
            groups.setdefault((case["cohort"], case["asset"], expected), [])
        for key in ((case["cohort"], "all"), (case["cohort"], band),
                    (case["cohort"], case["asset"], band)):
            groups[key].append(case)
    result = []
    for key, items in sorted(groups.items()):
        responses = [v["prospective_response"] for v in items if v["prospective_response"] is not None]
        progress = [r["contact_progress_50"] for r in responses if r["contact_progress_50"] is not None]
        result.append({"stratum": list(key), "stratum_status": "observed" if items else "no_episode_in_stratum",
                       "episodes": len(items),
                       "official_successes": sum(v["official_success"] for v in items),
                       "qualifying_closures": len(responses),
                       "open_command_two_queries": {
                           "yes": sum(r["open_command_in_two_queries"] is True for r in responses),
                           "no": sum(r["open_command_in_two_queries"] is False for r in responses),
                           "censored": sum(r["open_command_in_two_queries"] is None for r in responses)},
                       "post_open_recontact_with_close_by_episode_end": len(progress),
                       "recontact_progress_0p05_rad": {
                           "yes": sum(p["up_0p05_rad_during_bout"] is True for p in progress),
                           "no": sum(p["up_0p05_rad_during_bout"] is False for p in progress),
                           "censored": sum(p["up_0p05_rad_during_bout"] is None for p in progress)}})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", nargs="+", type=Path)
    parser.add_argument("--urdf", required=True, type=Path)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    arm = robot.arms_from_urdf(args.urdf)["left"]
    cases = [inspect(v, arm) for _, v in sorted(read_snapshots(args.archives).items())]
    if args.json:
        print(json.dumps({"schema": "lingbot-microwave-closure-screen-v1", "episodes": cases, "groups": summarize_groups(cases),
            "response_schema": "lingbot-microwave-development-response-v1",
            "response_definition": {
                "bands_rad": "<0.10, [0.10,0.70], >0.70 at the first qualifying finger closure.",
                "opening": "Any executed token with raw left-gripper opening command >0.8 in the next two newly issued queries. A truncated window with no observation of opening is censored.",
                "contact": "After the first post-anchor open command, observe a contact-free sample on reference 0's link, then contact from both driven fingers with applied command <0.2. The follow-up can extend beyond the two-query opening window.",
                "joint": "Check for joint 0 increasing by >=0.05 rad from recontact during the first continuous bilateral/close bout, for up to 50 executed transitions. Preserve continuous angle change and early termination."},
            "units": "Zero-based completed actions, metres converted to mm for Cartesian and physical finger coordinates.",
            "anchor": "First applied close command <0.2 with both measured fingers within 1 mm of zero after an earlier report of both fingers on the articulation link carrying expert reference 0.",
            "limits": "The contact geometry is the entire link. A point manifold or a zero-aperture reading cannot identify load-bearing handle purchase. Positive opening evidence is the original policy command >0.8."},
            ensure_ascii=False, allow_nan=False, indent=2))
    else:
        print("cohort\tseed\tasset\tsuccess\tsteps\tpeak_rad\tfinger_closure\tnext_query\tfirst_open_command\trecontact_while_closing\tangle_band\topening_window")
        for c in cases:
            e = c.get("closure") or {}
            response = c["prospective_response"] or {}
            print(c["cohort"], c["seed"], c["asset"], c["official_success"], c["steps"], c.get("joint_peak_rad"),
                  e.get("action"), e.get("next_query", {}).get("index"), e.get("first_raw_command_over_0p8"),
                  e.get("first_bilateral_recontact_with_close_command"), response.get("angle_band"),
                  response.get("query_window_status", c["response_eligibility"]), sep="\t")


if __name__ == "__main__":
    main()
