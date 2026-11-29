#!/usr/bin/env python3
"""Replay the edited Bell observations at Q1 on the same-device original service."""

from pathlib import Path
import sys

import numpy as np

import run_alarmclock_edit_trial as shared
from hammer_kinematics import RightArm
from summarize import read_object, require, write_report


TASK = "click_bell"
SEEDS = (3200007, 3200016)


def replay(runtime, output, paired_root, port):
    summary = read_object(paired_root / "quick_pair_summary.json")
    require(summary["complete"] and summary["repaired_of_2"] == summary["retained_of_2"] == 2,
            "Counterfactual sampling is limited to the four scored Bell development pairs")
    candidate_sha = summary["candidate_sha256"]
    expected = read_object(paired_root.parent/"weights/candidate_receipt.json")["edited_sha256"]
    require(candidate_sha == expected, "Pilot scores and saved candidate identity differ")
    arm = RightArm(runtime / "RoboTwin/assets/embodiments/aloha-agilex/urdf/arx5_description_isaac.urdf")
    reference = shared.paired.load_phase1(shared.locked.WSP/"phase1/phase1_eval.py")
    sys.path.insert(0, str(runtime / "lingbot-vla"))
    from deploy.websocket_client_policy import WebsocketClientPolicy

    output.mkdir(parents=True)
    records = []
    client = WebsocketClientPolicy(host="127.0.0.1", port=port)
    try:
        actual = client.get_server_metadata()
        require(actual["variant"] == "original" and actual["model_sha256"] == shared.paired.SOURCE_SHA
                and actual["policy_precision"] == "bfloat16", "Counterfactual requires the original paired policy")
        for seed in SEEDS:
            edited_root = paired_root / f"seed{seed}/candidate"
            candidate_server = read_object(edited_root / "server-source.json")
            require(candidate_server["gpu_uuid"] == actual["gpu_uuid"] and candidate_server["model_sha256"] == candidate_sha,
                    "The scored candidate used a different accelerator or checkpoint")
            path, episode = shared.audit.episodes(edited_root,TASK)[seed]
            queries, actions = shared.audit.timeline(path)
            query = queries[1]
            packet = path.parent / "observations/chunk_001.npz"
            replay = shared.audit.replay.Recording(packet,episode,query)
            request, recorded, noise_seed = shared.audit.replay.load_observation(replay,np)
            used = episode["timesteps"]-query["timestep"]
            executed = [actions[i] for i in range(query["timestep"],episode["timesteps"])]
            require(shared.audit.matches_commands(executed,recorded), "The edited packet does not match executed actions")
            reference.timed_reset(client, 90.)
            with reference.deadline(120., "fixed-observation original policy response"):
                response = client.infer({**request,"wsp_noise_seed":noise_seed})
            require(response["wsp_noise"] == query["noise"], "The original counterfactual initial noise differs")
            original_at_edited = np.asarray(response["action"], dtype=np.float32)
            require(original_at_edited.shape == recorded.shape == (50,14) and np.isfinite(original_at_edited).all(),
                    "Invalid original counterfactual commands")
            archived_original_root = runtime / f"failure_atlas/bell_hover_l4_original/click_bell_{seed}_q2/prefix"
            orig_path,orig_ep = shared.audit.episodes(archived_original_root,TASK)[seed]
            orig_queries,orig_actions = shared.audit.timeline(orig_path)
            follows_original_path = orig_queries[1]["input_sha256"] == query["input_sha256"]
            if follows_original_path:
                original_actions = [orig_actions[i] for i in range(50,min(100,orig_ep["timesteps"]))]
                require(shared.audit.matches_commands(original_actions,original_at_edited),
                        "The live original fails to reproduce the identical archived input")

            def z_mm(commands):
                return np.asarray([1000*(arm.forward(q)[0]@arm.tcp_offset)[2,3] for q in commands[:,7:13]])
            delta = z_mm(recorded[:used])-z_mm(original_at_edited[:used])
            file = output / f"{seed}_q1_actions.npz"
            np.savez_compressed(file, original_at_edited_input=original_at_edited, edited=recorded)
            records.append({"seed":seed,"same_input_as_archived_original":follows_original_path,"q1_steps_actually_executed":used,
                            "q1_input_packet_sha256":shared.paired.hash_file(packet),"q1_noise":query["noise"],
                            "edited_minus_original_right_z_per_executed_command_mm":delta.tolist(),
                            "original_counterfactual_and_edited_actions":file.name,"actions_sha256":shared.paired.hash_file(file)})
    finally:
        client._ws.close()
    result = {"schema":"wsp-bell-q1-original-counterfactual-v1","scope":"fixed observations, no simulated outcome",
              "edited_sha256":candidate_sha,"original_sha256":actual["model_sha256"],"gpu_uuid":actual["gpu_uuid"],"scenes":records}
    write_report(result,output/"counterfactual.json")
    return result
