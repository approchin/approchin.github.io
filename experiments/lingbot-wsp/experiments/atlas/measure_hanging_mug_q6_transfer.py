#!/usr/bin/env python3
"""Measure original wrist-to-mug transfer at Q5 rack contact and Q6 release."""

import argparse
import json
from pathlib import Path, PurePosixPath
import tarfile

import numpy as np

import derive_hanging_mug_release_phases as release
import inspect_failure_candidates as physics
from hammer_kinematics import RightArm, measured_pose
from measure_hanging_mug_contact_transfer import geometry
from prepare_bell_observed_stress_sources import INDEX_SHA, file_sha, sha
from recapture_hanging_mug_q6 import OBSERVABILITY_SHA, START, numeric_sha
from summarize import digest_json, require, write_report


WINDOW = 10
PRECONTACT_QUERY_START = 250
EVIDENCE_FILES = ("episode.json", "atlas.json", "physics.jsonl.gz", "trajectory.jsonl")


def millimeters(values):
    return np.round(values, 4).tolist()


def attached_point(pose, offset_mm):
    return pose[:3, :3] @ offset_mm + 1000 * pose[:3, 3]


def frozen_offset(pose, point_mm):
    return pose[:3,:3].T @ (point_mm-1000*pose[:3,3])


def audited_query(events, actions, row, start):
    query, = [e for e in events if e["event"] == "policy_chunk" and e["timestep"] == start]
    issued = actions[start:start+50]
    require(query["state"] == actions[start-1]["state_after"]
            and numeric_sha(query["state"],dtype=row["state_exact_dtype"]) == row["state_sha256"]
            and len(issued) == row["wire_commands_available"]
            and numeric_sha([e["action"] for e in issued]) == row["issued_action_f32_sha256"],
            "Issued query input or output differs from the original")
    return query["state"],len(issued)


def q5_contact_transfer(states, actions, phase, q5, input_joints, target):
    start = PRECONTACT_QUERY_START
    anchor = states[start-1]
    xy0, point0 = geometry(anchor)
    rack0 = point0[:2]-xy0
    measured_offset = frozen_offset(measured_pose(anchor["tcp_world"]["right"]),point0)
    command_offset = frozen_offset(target(input_joints),point0)
    contact = phase["first_rack_contact_after_airborne"]
    require(start < contact < START-3 and physics.proxy(anchor,"right","mug")
            and not physics.touches(anchor,"object/mug","object/rack")
            and all(not physics.touches(states[t],"object/mug","object/rack") for t in range(start,contact))
            and physics.touches(states[contact],"object/mug","object/rack"), "Incomparable Q5 contact anchor")
    result = {}
    for label,t in (("before_contact",contact-1),("first_contact",contact),
                    ("three_actions_after_contact",contact+3),("last_q5_action",START-1)):
        xy, point = geometry(states[t])
        rack = point[:2]-xy
        command_pose = target(np.asarray(actions[t]["action"],dtype="<f4"))
        by_command = attached_point(command_pose,command_offset)
        by_wrist = attached_point(measured_pose(states[t]["tcp_world"]["right"]),measured_offset)
        if t == START-1:
            archived = q5["precontact_rigid_Q5_forecast_oracle"]
            by_command_from_measured_anchor = attached_point(command_pose,measured_offset)
            require(np.allclose(np.r_[by_command[:2]-rack0,by_command[2]],archived["commanded_wrist_dx_dy_z_mm"],rtol=0,atol=.0001)
                    and np.allclose(np.r_[by_command_from_measured_anchor[:2]-rack0,by_command_from_measured_anchor[2]],
                              archived["measured_wrist_dx_dy_z_mm"],rtol=0,atol=.0001),"Published Q5 rigid forecast disagrees")
        result[label] = {"action":t,"actual_dx_dy_z_mm":millimeters(np.r_[xy,point[2]]),
                         "rigid_prediction_from_command_dx_dy_z_mm":millimeters(np.r_[by_command[:2]-rack,by_command[2]]),
                         "rigid_prediction_from_measured_wrist_dx_dy_z_mm":millimeters(np.r_[by_wrist[:2]-rack,by_wrist[2]]),
                         "mug_minus_measured_wrist_rigid_prediction_xyz_mm":millimeters(point-by_wrist),
                         "measured_minus_commanded_rigid_prediction_xyz_mm":millimeters(by_wrist-by_command),
                         "rack_midpoint_drift_xy_mm":millimeters(rack-rack0)}
    return result


def measure_episode(phase, observed, raw, arm):
    require(all(sha(blob) == phase["artifact_sha256"][name] == observed["artifact_sha256"][name]
                for name, blob in raw.items()), "Source episode evidence differs")
    ep = json.loads(raw["episode.json"])
    q5,q6 = observed["queries"][5:7]
    require(ep["actual_seed"] == phase["seed"] == observed["seed"]
            and ep["official_success"] is observed["official_success"] is phase["official_success"]
            and ep["task"] == release.TASK and ep["setting"] == "demo_randomized" and ep["instruction_type"] == "unseen"
            and ep["scene_parameters"] == phase["scene_parameters"],
            "Episode outcome, setting or identity differs")
    events = list(map(json.loads, raw["trajectory.jsonl"].splitlines()))
    actions = [e for e in events if e["event"] == "executed_action"]
    require([e["timestep"] for e in actions] == list(range(ep["timesteps"])),"Missing issued actions")
    q5_joints,q5_length = audited_query(events,actions,q5,PRECONTACT_QUERY_START)
    q6_joints,available = audited_query(events,actions,q6,START)
    require(q5_length==50,"Expected the complete original Q5 output")

    def target(joints):
        return arm.forward(joints[7:13])[0] @ arm.tcp_offset

    def compare(initial, states):
        table = [name for name in initial["scene_rigid_entities"] if name.rsplit("/",1)[-1] == "table"]
        require(table,"Missing named table")
        anchor = states[START-1]
        xy0, point0 = geometry(anchor)
        measured0 = measured_pose(anchor["tcp_world"]["right"])
        measured_grasp = frozen_offset(measured0,point0)
        command_grasp = frozen_offset(target(q6_joints),point0)
        opening = phase["right_opening_begins"]
        air = phase["first_right_airborne_proxy"]
        opening_check = next(t for t in range(phase["first_right_hold"]+1,len(states))
                             if states[t]["grippers"]["right"]["command"] > 0.2+physics.EPS)
        require(air+2 <= START-1 < opening == opening_check
                and physics.proxy(anchor,"right","mug") and physics.touches(anchor,"object/mug","object/rack")
                and not any(physics.touches(anchor,"object/mug",name) for name in table)
                and abs(xy0[1]) < 20 and point0[2] > 860
                and np.allclose(np.r_[xy0,point0[2]],q6["simulator_physics"]["dx_dy_z_mm"],rtol=0,atol=.000051),
                "Published Q6 eligibility differs from original sampled physics")
        rows = []
        for i in range(START-1,START+min(WINDOW,available)):
            state, action = states[i],actions[i]
            xy, point = geometry(state)
            current = measured_pose(state["tcp_world"]["right"])
            command = target(np.asarray(action["action"],dtype="<f4"))
            measured = attached_point(current,measured_grasp)
            commanded = attached_point(command,command_grasp)
            actual_fk = target(action["actual_joint_state_after"])
            error = np.linalg.norm(actual_fk[:3,3]-current[:3,3])*1000
            require(error < 1,"Actual-joint FK disagrees with sampled wrist")
            rows.append({"action":i,"actions_relative_to_first_opening":i-opening,
                         "dx_dy_z_mm":millimeters(np.r_[xy,point[2]]),
                         "right_gripper_command":float(state["grippers"]["right"]["command"]),
                         "right_multifinger":physics.proxy(state,"right","mug"),
                         "rack_contact":physics.touches(state,"object/mug","object/rack"),
                         "table_contact":any(physics.touches(state,"object/mug",name) for name in table),
                         "measured_wrist_delta_xyz_mm":millimeters(1000*(current[:3,3]-measured0[:3,3])),
                         "commanded_rigid_point_delta_xyz_mm":millimeters(commanded-point0),
                         "actual_point_delta_xyz_mm":millimeters(point-point0),
                         "actual_point_minus_measured_wrist_rigid_prediction_xyz_mm":millimeters(point-measured),
                         "measured_wrist_tracking_fk_error_mm":round(float(error),6)})
        before_opening = [row for row in rows[1:] if row["action"] < opening]
        delta = max((geometry(states[row["action"]])[0][0]-xy0[0] for row in before_opening),default=None)
        rightward_needed = max(0.,-20-float(xy0[0]))
        pre_open_steps = opening-START
        return {"q5_first_rack_contact":q5_contact_transfer(states,actions,phase,q5,q5_joints,target),
                "first_opening_action":opening,"pre_opening_q6_actions":pre_open_steps,
                "observed_pre_opening_actions":len(before_opening),
                "signed_x_distance_outside_band_mm":round(float(abs(xy0[0])-20),4),
                "rightward_shift_to_left_boundary_mm":round(rightward_needed,4),
                "minimum_average_rightward_shift_mm_per_action_at_original_open_time":
                    round(rightward_needed/pre_open_steps,4) if rightward_needed and pre_open_steps else None,
                "largest_observed_signed_rightward_displacement_before_opening_mm":
                    round(float(delta),4) if delta is not None else None,
                "window":rows}

    measured = physics.analyze_physics(ep,json.loads(raw["atlas.json"]),raw["physics.jsonl.gz"],compare)
    require("window" in measured, "Incomplete physical samples in an eligible source case")
    return {"seed":ep["actual_seed"],"asset":observed["asset"],"official_success":ep["official_success"],
            "source_archive":phase["archive"],"source_sha256":{name:sha(data) for name,data in raw.items()},
            "q6_issued_commands":available,**measured}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("index","release-phases","observability","urdf","output"):
        parser.add_argument("--"+arg,type=Path,required=True)
    args = parser.parse_args()
    require(file_sha(args.index) == INDEX_SHA and file_sha(args.observability) == OBSERVABILITY_SHA,
            "Expected the verified 1050-case public Atlas and Q6 observations")
    observed = json.loads(args.observability.read_bytes())
    report = json.loads(args.release_phases.read_bytes())
    require(file_sha(args.release_phases) == observed["release_phases_sha256"]
            and report["atlas_manifest_sha256"] == release.ATLAS_HEAD, "Phase source differs")
    sources = {row["name"]:row for row in json.loads(args.index.read_bytes())["archive_order"]}
    rows = {row["seed"]:row for row in report["episodes"]}
    arm = RightArm(args.urdf)
    eligible = [row for row in observed["episodes"] if row["queries"][6]["simulator_physics"]["rack_supported_x_test"]]
    require(len(rows) == len(observed["episodes"]) == 24 and len(eligible) == 4,"Unexpected public Q6 cohort")
    result = []
    for row in eligible:
        phase = rows[row["seed"]]
        path = args.index.parent/phase["archive"]
        source = sources[path.name]
        require(path.stat().st_size == source["bytes"] and file_sha(path) == source["sha256"],"Atlas increment changed")
        with tarfile.open(path,"r:gz") as bundle:
            directory = PurePosixPath(phase["episode_member"]).parent
            raw = {name:bundle.extractfile(str(directory/name)).read() for name in EVIDENCE_FILES}
        result.append(measure_episode(phase,row,raw,arm))
    record = {"schema":"wsp-hanging-mug-observed-q6-transfer-v1","task":release.TASK,
              "source_index_sha256":INDEX_SHA,"source_observability_sha256":OBSERVABILITY_SHA,
              "source_release_phases_sha256":observed["release_phases_sha256"],"source_urdf_sha256":file_sha(args.urdf),
              "scope":"Official original observed rollouts, with separate commanded wrist, measured wrist, and tracked mug functional point. No new policy queries or actions.",
              "public_q6_cases":len(rows),"phase_eligible_q6_cases":len(result),
              "measured_window":"Action ends 299 through at most 309. The pre-opening comparison uses only issued Q6 actions strictly before the first original opening command. The rigid prediction freezes the point in the input-time wrist frame. Geometry uses sampled simulator telemetry for diagnosis.",
              "cases":result}
    write_report({**record,"content_sha256":digest_json(record)},args.output)


if __name__ == "__main__":
    main()
