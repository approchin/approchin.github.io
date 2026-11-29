#!/usr/bin/env python3
"""Verify and match Q1 packets from the two already observed original Bell packs."""
import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory

import numpy as np

from audit_capture import matches_commands, replay, timeline
from hammer_kinematics import measured_pose, rotation_error
from inspect_failure_candidates import analyze_physics, check, sha
from run_bell_hover_edit_trial import validate_noise
from summarize import CHECKPOINT_SHA, EPISODE_IDENTITY, LINGBOT_REVISION, ROBOTWIN_REVISION

ARCHIVES = (
    ("first24", "first", 0, "7757e93d5423d0eac7590e33b06b5a451a7ab49ec2912f38afde54e89014daf2"),
    ("additional24", "expanded", 24, "5c23ea5a8848dd440744fbad018b50d541e3b0268d49ef84a6c3a3b99b9632d5"),
)
FILES = ("episode.json", "atlas.json", "physics.jsonl.gz", "trajectory.jsonl",
         "observations/chunk_001.npz")
PREFIX = "original/click_bell/"
PHASE_STRICT = (False, True)


def read_originals(path, stage):
    ledger_name = f"original_panel_{stage}.json"
    names = {ledger_name, *(PREFIX + name for name in ("run.json", "server-source.json", "stages.jsonl"))}
    roots, documents = {}, {}
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            if not member.isfile():
                continue
            name = member.name
            if name in names:
                check(name not in documents, f"duplicate source document {name}")
                documents[name] = archive.extractfile(member).read()
            if name.startswith(PREFIX + "click_bell/rollouts/"):
                folder, key = name.removeprefix(PREFIX + "click_bell/rollouts/").split("/", 1)
                if key in FILES:
                    row = roots.setdefault(folder, {})
                    check(key not in row, f"duplicate source member {name}")
                    row[key] = archive.extractfile(member).read()
    index = json.loads(documents[ledger_name])
    run = json.loads(documents[PREFIX + "run.json"])["protocol"]
    server = json.loads(documents[PREFIX + "server-source.json"])
    connected = [json.loads(line) for line in documents[PREFIX + "stages.jsonl"].splitlines()]
    devices = {row["attempt_id"]: row["metadata"] for row in connected
               if row["event"] == "policy_connected" and row["task"] == "click_bell"}
    check(sha(documents[PREFIX+"run.json"]) == index["original_run_sha256"]
          and run["tasks"] == ["click_bell"] and run["run_seed"] == 732
          and run["task_setting"] == "demo_randomized" and run["instruction_type"] == "unseen"
          and run["lingbot_git"] == LINGBOT_REVISION and run["robotwin_git"] == ROBOTWIN_REVISION
          and run["saved_query_indices"] == [0, 1] and run["policy_action_chunk_size"] == 50, "original run protocol")
    check(server["variant"] == "original" and server["model_sha256"] == CHECKPOINT_SHA
          and server["gpu_uuid"] == index["gpu_uuid"] and server["gpu_name"] == "NVIDIA L4"
          and server["lingbot_commit"] == LINGBOT_REVISION and server["policy_precision"] == "bfloat16"
          and all(server[key] == expected for key, expected in run["arm"].items()), "original server receipt")
    source = {"file": path.name, "ledger_sha256": sha(documents[ledger_name]),
              "run_sha256": sha(documents[PREFIX+"run.json"]),
              "server_sha256": sha(documents[PREFIX+"server-source.json"]),
              "stages_sha256": sha(documents[PREFIX+"stages.jsonl"]),
              "gpu_uuid": server["gpu_uuid"], "gpu_name": server["gpu_name"],
              "model_sha256": CHECKPOINT_SHA, "lingbot_revision": LINGBOT_REVISION,
              "robotwin_revision": ROBOTWIN_REVISION, "policy_precision": server["policy_precision"]}
    return roots, index["cases"], server, devices, source


def physical(initial, states, arm, query):
    ref = initial["task_reference"]
    check(ref["actor"] == "bell" and ref["contact_point_id"] == 0 and ref["closed_command_side"] == arm,
          "wrong bell target or arm")
    body = initial["actors"]["bell"]["body"]
    hands = {side: set(grip["driven_contact_bodies"] + grip["fixed_contact_bodies"])
             for side, grip in initial["grippers"].items()}

    def touch(sample, labels):
        return any(body in row[:2] and labels.intersection(row[:2]) and row[2] > 0
                   for row in sample["contacts"])

    all_hands = hands["left"] | hands["right"]
    reset, *contact_flags = [touch(sample, all_hands) for sample in (initial["state"], *states)]
    out = {"reset_either_hand_touch": reset,
           "first_either_hand_touch_action0": next((i for i,v in enumerate(contact_flags) if v), None),
           "first_active_hand_touch_action0": next((i for i,s in enumerate(states) if touch(s,hands[arm])), None),
           "either_hand_touch_samples": sum(contact_flags),
           "pre_q1_either_hand_touch": reset or any(contact_flags[:50]),
           "no_sampled_touch_entire_episode": not reset and not any(contact_flags)}
    if len(states) < 50 or query is None:
        return out
    state = states[49]
    tcp = measured_pose(state["tcp_world"][arm])
    local = initial["actors"]["bell"]["local_reference_data"]
    frame = np.array(local["contact_points_pose"][0])
    frame[:3,3] *= np.asarray(local["scale"])
    frame = measured_pose(state["objects"]["bell"]["pose"]) @ frame
    bell = query["bell_geometry"]
    check(bell["active_arm"] == arm
          and np.linalg.norm(tcp[:3,3] - bell["tcp_world_m"]) < 1e-6
          and np.linalg.norm(frame[:3,3] - bell["bell_top_world_m"]) < 1e-6,
          "action 49 and recorded Q1 do not identify the same bell/TCP geometry")
    rel = np.linalg.solve(frame, tcp)
    grip = state["grippers"][arm]
    finger_mm = [1000*v for v in grip["finger_qpos"]]
    out["at_action49"] = {"tcp_world_mm": (1000*tcp[:3,3]).tolist(),
                          "tcp_world_quaternion_wxyz": state["tcp_world"][arm][3:],
                          "button_world_mm": (1000*frame[:3,3]).tolist(),
                          "tcp_minus_button_in_world_axes_mm": (1000*(tcp[:3,3]-frame[:3,3])).tolist(),
                          "tcp_in_button_axes_mm": (1000*rel[:3,3]).tolist(),
                          "tcp_in_button_axes_rotation": rel[:3,:3].tolist(),
                          "active_gripper_command": grip["command"],
                          "active_finger_qpos_mm": finger_mm,
                          "active_closed_le_1mm": max(map(abs, finger_mm)) <= 1}
    return out


def case(raw, bound, server, devices, scratch):
    ep, meta = map(json.loads, [raw["episode.json"], raw["atlas.json"]])
    seed = ep["actual_seed"]
    arm, asset = (ep["scene_parameters"][key] for key in ("{a}", "{A}"))
    digest = {"source_episode_sha256": sha(raw["episode.json"]),
              "trajectory_sha256": sha(raw["trajectory.jsonl"]),
              "physics_sha256": sha(raw["physics.jsonl.gz"])}
    identity = {"seed": seed, "index": ep["episode_index"], "requested_seed": ep["requested_seed"],
                "original_success": ep["official_success"], "arm": arm, **digest}
    check(all(meta[key] == ep[key] for key in EPISODE_IDENTITY + ("instruction", "scene_parameters"))
          and all(bound[key] == value for key,value in identity.items())
          and ep["task"] == "click_bell" and ep["run_seed"] == 732
          and ep["setting"] == "demo_randomized" and ep["instruction_type"] == "unseen"
          and devices[ep["attempt_id"]] == server, f"source identity {seed}")
    ep_path = scratch/"episode.json"
    (scratch/"trajectory.jsonl").write_bytes(raw["trajectory.jsonl"])
    queries, actions = timeline(ep_path)
    check(list(queries) == list(range(ep["policy_queries"]))
          and list(actions) == list(range(ep["timesteps"])), f"original timeline {seed}")
    query = queries.get(1)
    row = {**identity, "asset": asset, "attempt_id": ep["attempt_id"], "timesteps": ep["timesteps"],
           "q1_executed": max(0,min(50,ep["timesteps"]-50))}
    row.update(analyze_physics(ep,meta,raw["physics.jsonl.gz"],lambda first, states:physical(first,states,arm,query)))
    row["q1_native"] = None
    if query is not None and (packet := raw.get(FILES[-1])) is not None:
        packet_sha = sha(packet)
        check(packet_sha == bound["native_packet_sha256"][1], f"published Q1 packet SHA {seed}")
        packet_path = scratch/"chunk_001.npz"
        packet_path.write_bytes(packet)
        request, commands, _ = replay.load_observation(replay.Recording(packet_path, ep, query),np)
        validate_noise({1: query}, seed)
        executed = np.asarray([actions[i] for i in range(50,50 + row["q1_executed"])],dtype=np.float32)
        check(matches_commands(executed.tolist(), commands),f"original Q1 command bytes {seed}")
        prompt_sha = sha(request["task"].encode())
        check(prompt_sha == meta["instruction_sha256"], f"instruction SHA {seed}")
        row["q1_native"] = {"packet_sha256": packet_sha, "inputs_sha256": query["input_sha256"],
                            "instruction_sha256": prompt_sha, "archived_bf16_noise_receipt": query["noise"],
                            "returned_50x14_f32_sha256": sha(commands.tobytes()),
                            "executed_q1_f32_sha256": sha(executed.tobytes()),
                            "executed_first_five_f32_sha256": sha(executed[:5].tobytes()) if len(executed)>=5 else None}
    return row


def phase(row):
    if row["q1_native"] is None or row["q1_executed"] < 5 or "at_action49" not in row:
        return None
    return (row["pre_q1_either_hand_touch"], row["at_action49"]["active_closed_le_1mm"])


def distance(a, b):
    x,y = a["at_action49"], b["at_action49"]
    wx = measured_pose(x["tcp_world_mm"] + x["tcp_world_quaternion_wxyz"])[:3,:3]
    wy = measured_pose(y["tcp_world_mm"] + y["tcp_world_quaternion_wxyz"])[:3,:3]
    return {"world_tcp_distance_mm": float(np.linalg.norm(np.subtract(x["tcp_world_mm"], y["tcp_world_mm"]))),
            "world_tcp_rotation_deg": float(np.degrees(rotation_error(wx,wy))),
            "button_axes_tcp_distance_mm": float(np.linalg.norm(np.subtract(x["tcp_in_button_axes_mm"], y["tcp_in_button_axes_mm"]))),
            "button_axes_tcp_rotation_deg": float(np.degrees(rotation_error(np.asarray(x["tcp_in_button_axes_rotation"]),
                                                                           np.asarray(y["tcp_in_button_axes_rotation"]))))}


def pairs(rows, arm):
    cases = [r for r in rows if r["arm"] == arm and phase(r) == PHASE_STRICT]
    edges = [{"failure": f["seed"], "success": s["seed"], "asset": f["asset"],
              "failure_no_sampled_touch": f["no_sampled_touch_entire_episode"], **distance(f,s)}
             for f in cases if not f["original_success"] for s in cases
             if s["original_success"] and s["asset"] == f["asset"]]
    options = [()] + [(edge,) for edge in edges]
    options += [(a,b) for a,b in combinations(edges,2) if a["failure"] != b["failure"] and a["success"] != b["success"]]
    score = lambda option: (-len(option), -sum(r["failure_no_sampled_touch"] for r in option),
                            sum(r["world_tcp_distance_mm"] for r in option),
                            tuple((r["failure"],r["success"]) for r in option))
    return list(min(options, key=score))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive-root",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    args = cli.parse_args()
    rows, sources = [], []
    with TemporaryDirectory() as work:
        for suffix,stage,start,expected in ARCHIVES:
            archive = args.archive_root/f"lingbot_bell_independent_validation_{suffix}.tgz"
            check(replay.hash_file(archive)==expected, "fixed original archive SHA")
            roots, ledger, server, devices, src = read_originals(archive, stage)
            bound = {r["seed"]: r for r in ledger[start:start+24]}
            check(len(bound)==len(roots)==24, "original panel size")
            for raw in roots.values():
                r = case(raw,bound[json.loads(raw["episode.json"])["actual_seed"]],server,devices,Path(work))
                r["archive"] = suffix
                rows.append(r)
            sources.append({**src,"archive_sha256": expected})
    rows.sort(key=lambda r:r["index"])
    check([r["index"] for r in rows]==list(range(48)) and len({r["seed"] for r in rows})==48, "public 48 original identity")
    check(len({s["gpu_uuid"] for s in sources})==1, "different recording GPU UUIDs")
    selected = {arm:pairs(rows,arm) for arm in ("left","right")}
    counts = Counter((r["arm"],r["asset"],r["original_success"],r["q1_native"] is not None,
                      r["q1_executed"]>=5, phase(r)==PHASE_STRICT) for r in rows)
    out = {"schema":"wsp-bell-public-q1-original-pairs-v1","sources":sources,
           "criteria":{"scope":"already observed public randomization, original packets only",
                       "anchor":"completed action index 49; Q1 starts at action index 50",
                       "phase":"both active finger joints <=1 mm in magnitude, and neither hand samples bell contact from reset through index 49",
                       "selection":"same arm and asset, Q1 native, at least five actual Q1 actions, max two disjoint pairs per arm, maximize pair count then no-touch failures then minimize summed absolute world TCP distance",
                       "contact":"archived reset and action-end samples; contacts between samples are unobserved",
                       "noise":"Q1 packet seed checked against deterministic derivation and archived BF16 noise receipt; tensor bytes are absent",
                       "activations":"no original internal activation arrays are read or regenerated"},
           "coverage":[dict(zip(("arm","asset","official_success","native_q1","exec_ge5","matched_phase","count"),(*key,n)))
                       for key,n in sorted(counts.items())],
           "selected_pairs":selected,
           "episodes":[{**r, "q1_native":r["q1_native"] if any(r["seed"] in (p["failure"],p["success"]) for ps in selected.values() for p in ps)
                         else (r["q1_native"] is not None)} for r in rows]}
    with args.out.open("x") as output:
        json.dump(out,output,sort_keys=True,separators=(",",":"),allow_nan=False)
        output.write("\n")
    print(json.dumps({"selected_pairs":selected,"coverage":out["coverage"],
                      "report":str(args.out),"sha256":replay.hash_file(args.out)},ensure_ascii=False))


if __name__ == "__main__":
    main()
