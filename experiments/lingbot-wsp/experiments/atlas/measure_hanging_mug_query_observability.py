#!/usr/bin/env python3
"""Compare original query inputs with separately sampled mug/rack physics on the public Atlas."""
import argparse
from collections import Counter
import gzip
import io
import json
from pathlib import Path, PurePosixPath
import tarfile
import tempfile

import numpy as np

import derive_hanging_mug_release_phases as release
import inspect_failure_candidates as physics
from hammer_kinematics import RightArm, measured_pose
from measure_hanging_mug_contact_transfer import geometry
from prepare_bell_observed_stress_sources import INDEX_SHA, REQUIRED, file_sha, measure_source, sha
from summarize import digest_json, require, write_report


def mm(value):
    return np.round(value, 4).tolist()


def head_video(video, queries, keyframes, executed, success):
    import cv2

    with tempfile.TemporaryDirectory() as temporary:
        path = Path(temporary) / "head.mp4"
        path.write_bytes(video)
        cap = cv2.VideoCapture(str(path))
        require(cap.isOpened(), "Cannot decode archived head video")
        try:
            count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            require(count == executed + int(success), "Video count disagrees with the official action loop")
            with np.load(io.BytesIO(keyframes), allow_pickle=False) as z:
                known = {0: z["head_first"], int(z["last_policy_query_timestep"]): z["head_last_policy_query"]}
            for q in queries:
                start = 50*q["query"]
                require(cap.set(cv2.CAP_PROP_POS_FRAMES, start), "Cannot seek to the archived query")
                ok, bgr = cap.read()
                require(ok and bgr is not None, "Cannot decode query frame")
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                digest = sha(rgb.tobytes())
                q["decoded_head_video"] = {"frame": start, "shape": list(rgb.shape), "rgb_sha256": digest,
                    "equals_native_head": digest == q["input_sha256"]["observation.images.cam_high"],
                    "mean_abs_error_vs_saved_rgb_0_to_255": (float(np.abs(rgb.astype(float)-known[start]).mean())
                                                            if start in known else None)}
        finally:
            cap.release()
    return {"frames": count, "decoder": "OpenCV "+cv2.__version__, "sha256": sha(video)}


def audit_scene(row, raw, device, video_bytes, arm, video):
    folder = PurePosixPath(row["episode_member"]).parent
    require(all(sha(raw[k]) == v for k, v in row["artifact_sha256"].items()), "Episode artifact changed")
    source, recording = measure_source(raw, folder, device, row["archive"])
    events = [json.loads(line) for line in raw["trajectory.jsonl"].splitlines()]
    chunks = [event for event in events if event["event"] == "policy_chunk"]
    actions = [event for event in events if event["event"] == "executed_action"]
    with gzip.GzipFile(fileobj=io.BytesIO(raw["physics.jsonl.gz"])) as stream:
        header = json.loads(next(stream))["state"]
        states = [json.loads(line)["state"] for line in stream]
    tables = [name for name in header["scene_rigid_entities"] if name.rsplit("/", 1)[-1] == "table"]
    require(bool(tables), "No named table")
    live = release.stages(header, states, row["seed"])
    timing = {k: live[k] for k in ("first_right_hold", "first_right_airborne_proxy",
              "first_rack_contact_after_airborne", "right_opening_begins", "first_right_full_open")}
    require(all(row[k] == v for k, v in timing.items()), "Archived phase disagrees with raw physics")

    def sample(state, index):
        xy, world = geometry(state)
        held = physics.proxy(state, "right", "mug")
        rack = physics.touches(state, "object/mug", "object/rack")
        table = any(physics.touches(state, "object/mug", name) for name in tables)
        air = timing["first_right_airborne_proxy"]
        # The existing airborne definition needs three consecutive samples. At
        # input time only declare it once all three lie in the observed prefix.
        airborne_seen = air is not None and index >= air + 2
        before_open = index < timing["right_opening_begins"]
        eligible = bool(airborne_seen and held and rack and not table and before_open
                        and abs(xy[1]) < 20 and world[2] > 860)
        return {"dx_dy_z_mm": mm(np.r_[xy, world[2]]), "right_multifinger": bool(held),
                "rack_contact": bool(rack), "table_contact": bool(table),
                "airborne_seen": airborne_seen, "before_right_open": before_open,
                "rack_supported_x_test": eligible, "left_of_x_band": bool(eligible and xy[0] <= -20)}

    def target_tcp(q):
        return (arm.forward(q[7:13])[0] @ arm.tcp_offset)[:3, 3] * 1000

    first_supported = first_left = None
    left_intervals = []
    for t in range(timing["right_opening_begins"]):
        observation = sample(states[t], t)
        if observation["rack_supported_x_test"] and first_supported is None:
            first_supported = t
        if observation["left_of_x_band"] and first_left is None:
            first_left = t
        if observation["left_of_x_band"]:
            if left_intervals and left_intervals[-1][1] == t-1:
                left_intervals[-1][1] = t
            else:
                left_intervals.append([t, t])
    query_rows = []
    for k, q in enumerate(source["queries"][:7]):
        start = q["timestep"]
        policy_state = chunks[k]["state"]
        exact = [dt for dt in ("<f8", "<f4") if sha(np.asarray(policy_state, dtype=dt).tobytes())
                 == q["input_sha256"]["observation.state"]]
        require(len(exact) == 1 and len(policy_state) == 14, "Cannot reconstruct native input state bytes")
        actual = states[start-1] if start else header["state"]
        action = recording["actions"][start:start+q["executed_commands"]]
        commanded = target_tcp(policy_state)
        measured = 1000 * np.asarray(actual["tcp_world"]["right"][:3])
        discrepancy = None
        if start:
            measured_joints = actions[start-1]["actual_joint_state_after"]
            discrepancy = float(np.linalg.norm(target_tcp(measured_joints) - measured))
            require(discrepancy < 1, "Right TCP from actual joints differs by at least 1 mm")
        packet = q["atlas_native_packet"]
        physical = sample(actual, start-1)
        rigid_forecast = None
        if k == 5 and physical["right_multifinger"] and physical["airborne_seen"] and not physical["rack_contact"]:
            # Only the Q5 packet's original output, input-time grasp and input-time
            # rack enter the forecast. Subsequent physics supplies its audit target.
            xy, mug_at_input = geometry(actual)
            midpoint = mug_at_input[:2] - xy
            target = arm.forward(action[-1,7:13])[0] @ arm.tcp_offset
            frames = {"commanded": arm.forward(policy_state[7:13])[0] @ arm.tcp_offset,
                      "measured": measured_pose(actual["tcp_world"]["right"])}
            rigid_forecast = {}
            for label, frame in frames.items():
                local = frame[:3,:3].T @ (mug_at_input - 1000*frame[:3,3])
                prediction = target[:3,:3] @ local + 1000*target[:3,3]
                rigid_forecast[label+"_wrist_dx_dy_z_mm"] = mm(np.r_[prediction[:2] - midpoint, prediction[2]])
        query_rows.append({"query": k, "sample_after_action": start-1 if start else None,
            "state_exact_dtype": exact[0], "state_sha256": q["input_sha256"]["observation.state"],
            "input_sha256": q["input_sha256"], "noise": q["noise"], "right_gripper_input": policy_state[13],
            "right_commanded_tcp_mm_from_input": mm(commanded),
            "right_measured_tcp_mm_telemetry": mm(measured),
            "actual_joint_fk_error_mm": discrepancy,
            "right_commanded_tcp_mm_last_executed_output": mm(target_tcp(action[-1])),
            "right_raw_grip_first_last_output": [float(action[0,13]), float(action[-1,13])],
            "issued_action_f32_sha256": q["issued_action_f32_sha256"],
            "wire_commands_available": len(action), "full50_issued": len(action) == 50,
            "full_native_packet": packet is not None, "exact_head_keyframe": start in source["head_keyframes_verified_at_actions"],
            "simulator_physics": physical, "precontact_rigid_Q5_forecast_oracle": rigid_forecast})
    video_record = head_video(video, query_rows, raw["keyframes.npz"], len(actions), row["official_success"]) if video is not None else None
    return {"seed": row["seed"], "official_success": row["official_success"], "asset": row["scene_parameters"]["{A}"],
            "gpu": device["gpu_name"], "gpu_uuid": device["gpu_uuid"], "archive": row["archive"],
            "episode_member": row["episode_member"], "artifact_sha256": source["artifact_sha256"],
            "instruction_sha256": source["instruction_sha256"], "total_actions": len(actions),
            "head_mp4_bytes": video_bytes, "head_video_decoding": video_record, "timing": timing,
            "rack_supported_left_intervals_before_open": left_intervals,
            "first_rack_supported_x_test_action": first_supported,
            "first_rack_supported_left_of_x_band_action": first_left, "queries": query_rows}


def inspect(index, phases, urdf, decode_video=False):
    require(file_sha(index) == INDEX_SHA, "Expected immutable public Atlas 1050 index")
    phase = json.loads(phases.read_bytes())
    expected = phase.pop("content_sha256")
    require(digest_json(phase) == expected and phase["source_index_sha256"] == INDEX_SHA
            and phase["atlas_manifest_sha256"] == release.ATLAS_HEAD, "Public phase digest differs")
    specs = {item["name"]: item for item in json.loads(index.read_bytes())["archive_order"]}
    arm = RightArm(urdf)
    rows = []
    for name in release.INCREMENTS:
        path = index.parent / name
        require(path.stat().st_size == specs[name]["bytes"] and file_sha(path) == specs[name]["sha256"], "Increment changed")
        cases = {PurePosixPath(r["episode_member"]).parent: r for r in phase["episodes"] if r["archive"] == name}
        payload = {d: {} for d in cases}
        videos, video_content, devices = {}, {}, {}
        with tarfile.open(path, "r|*") as tar:
            for member in tar:
                if not member.isfile():
                    continue
                d = PurePosixPath(member.name)
                if member.name == "runs/hanging_mug/stages.jsonl":
                    for e in map(json.loads, tar.extractfile(member)):
                        if e["event"] == "policy_connected":
                            devices[e["attempt_id"]] = e["metadata"]
                elif d.parent in cases and d.name in REQUIRED:
                    payload[d.parent][d.name] = tar.extractfile(member).read()
                elif d.parent in cases and d.name == "video.mp4":
                    videos[d.parent] = member.size
                    if decode_video:
                        video_content[d.parent] = tar.extractfile(member).read()
                elif d.parent.parent in cases and d.parent.name == "observations" and d.suffix == ".npz":
                    payload[d.parent.parent]["observations/"+d.name] = tar.extractfile(member).read()
        for d, row in cases.items():
            require(row["source_gpu"]["gpu_uuid"] == devices[row["source_attempt_id"]]["gpu_uuid"], "Original device differs")
            rows.append(audit_scene(row, payload[d], devices[row["source_attempt_id"]], videos.get(d, 0), arm, video_content.get(d)))
    rows.sort(key=lambda r: r["seed"])
    require(len({r["seed"] for r in rows}) == len(rows) == 24, "Incomplete observed mug roster")
    groups = []
    for k in range(7):
        subset = [r["queries"][k] for r in rows if len(r["queries"]) > k]
        groups.append({"query": k, "scenes": len(subset), "native_state_dtypes": dict(Counter(q["state_exact_dtype"] for q in subset)),
                       "raw_full50_issued": sum(q["full50_issued"] for q in subset),
                       "native_packets": sum(q["full_native_packet"] for q in subset),
                       "exact_head": sum(q["exact_head_keyframe"] for q in subset),
                       "decoded_head_equal_to_native": (sum(q["decoded_head_video"]["equals_native_head"] for q in subset)
                                                        if decode_video else None),
                       **{key: sum(q["simulator_physics"][key] for q in subset) for key in
                            ("right_multifinger", "rack_contact", "airborne_seen", "rack_supported_x_test", "left_of_x_band")}})
    return {"schema": "wsp-hanging-mug-public-query-observability-v1", "source_index_sha256": INDEX_SHA,
            "release_phases_sha256": file_sha(phases), "urdf_sha256": file_sha(urdf),
            "scope": "Recorded randomized official originals. Policy state is commanded joints/grippers. FK estimates commanded TCP. Object offsets and contact are simulator-only. MP4 is encoded head-only video.",
            "physical_rule": "After three airborne samples and before right opening, currently right multifinger-held and rack-contacting, table-free, |dy|<20 mm and z>860 mm. Left miss is dx<=-20 mm.",
            "forecast_scope": "Q5 input-time simulator mug point and rack midpoint plus actual original Q5 final action. Propagate a fixed grasp in either commanded or measured right TCP frame. Predicted end pose is diagnostic, not information already proven available to the policy or a model-based action correction.",
            "groups": groups, "episodes": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("index", "release-phases", "urdf", "output"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--decode-head-video", action="store_true", help="Inspect public head-only MP4 with OpenCV")
    args = parser.parse_args()
    write_report(inspect(args.index, args.release_phases, args.urdf, args.decode_head_video), args.output)


if __name__ == "__main__":
    main()
