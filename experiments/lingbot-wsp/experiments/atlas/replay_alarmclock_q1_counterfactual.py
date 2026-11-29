#!/usr/bin/env python3
"""Measure V6's Q1 action effect on its own recorded Alarm Clock inputs."""

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from audit_capture import episodes, matches_commands, replay as native, timeline
from measure_alarmclock import arms_from_urdf
import run_alarmclock_edit_trial as trial
from summarize import digest_json, is_sha256, read_object, require, write_report


V6_VARIANT = "alarmclock_protected_v6_l4"
V6_SHA = "c8635d5a3cd9875927fe467479b62a87270dfd8476d75f2db2acc155f6b50fb4"
L4_PANEL_SHA = "f3411964b62c43c90c9769e1b17d2b9ef247b3abe4252dc2ad334122b304ca48"
DISCOVERY = (3300014, 3300037, 3300013, 3300032)
HOLD_BACK = (3300028, 3300001)
Q1 = 1
START = native.ACTION_STEPS
LATE = [5, 6]
GUARD_MM = 0.5
URDF = "RoboTwin/assets/embodiments/aloha-agilex/urdf/arx5_description_isaac.urdf"
RUNTIME_FIELDS = ("gpu_uuid", "gpu_name", "torch", "cuda", "policy_precision", "lingbot_commit",
                  "config_sha256", "pair_protocol", "replay_core_sha256")
sha = trial.paired.hash_file


@dataclass
class Capture:
    episode: dict
    queries: dict
    request: dict
    commands: np.ndarray
    used: int
    server: dict
    hashes: dict


def captures_root(root, seed):
    return root / f"seed{seed}" / "candidate"


def read_capture(root, seed, variant, digest, episode_sha, source_episode_sha, compiler=None):
    protocol_path, receipt = root / "run.json", root / "server-source.json"
    protocol, server = read_object(protocol_path)["protocol"], read_object(receipt)
    source_panel = trial.PANEL_SHA if variant == "original" else L4_PANEL_SHA
    require(protocol["tasks"] == [trial.TASK] and protocol["run_seed"] == 32
            and protocol["initial_candidate_seed"] == seed and protocol["specialty_diagnostic"] == trial.SCHEMA
            and protocol["task_setting"] == "demo_randomized" and protocol["instruction_type"] == "unseen"
            and protocol["policy_action_chunk_size"] == START and protocol["checkpoint"] == variant
            and protocol["original_panel_sha256"] == source_panel and protocol["lingbot_git"] == native.LINGBOT_REVISION
            and protocol["robotwin_git"] == trial.atlas.ROBOTWIN_REVISION
            and protocol["source_original_episode_sha256"] == source_episode_sha
            and protocol["checkpoint_revision_expected_on_server"] == f"sha256:{digest}"
            and server["variant"] == variant and server["model_sha256"] == digest
            and server["lingbot_commit"] == native.LINGBOT_REVISION and server["policy_precision"] == "bfloat16"
            and server["gpu_name"] == "NVIDIA L4" and bool(server["gpu_uuid"])
            and server["config_sha256"] == native.CONFIG_HASHES and server["pair_protocol"] == native.PAIR_PROTOCOL
            and all(server.get(key) == value for key, value in protocol["arm"].items()),
            f"Policy receipt or Development protocol differs for {seed}/{variant}")
    if compiler is not None:
        require(all(protocol["candidate_compiler"].get(key) == value for key, value in compiler.items()),
                f"The V6 materialization receipt differs for {seed}")
    path, episode = episodes(root, trial.TASK)[seed]
    require(sha(path) == episode_sha and episode["run_seed"] == 32
            and episode["requested_seed"] == seed and episode["setting"] == protocol["task_setting"]
            and episode["instruction_type"] == protocol["instruction_type"] and episode["scene_parameters"]["{a}"] == "left",
            f"Archived episode differs from its pair receipt for {seed}/{variant}")
    trace = path.parent / "trajectory.jsonl"
    queries, actions = timeline(path)
    gate_path = path.parent / "first-query-gate.json"
    gate = read_object(gate_path)
    require(list(queries) == list(range(episode["policy_queries"])) and list(actions) == list(range(episode["timesteps"]))
            and (root / episode["trajectory"]).resolve() == trace.resolve()
            and gate["schema"] == trial.SCHEMA and gate["task"] == trial.TASK and gate["actual_seed"] == seed
            and gate["initial_input_sha256"] == queries[0]["input_sha256"]
            and gate["first_chunk_flow_seed"] == queries[0]["noise"]["seed"]
            and gate["instruction_sha256"] == hashlib.sha256(episode["instruction"].encode()).hexdigest()
            and gate["source_episode_sha256"] == protocol["source_original_episode_sha256"]
            and gate["variant"] == variant and gate["model_sha256"] == digest,
            f"Incomplete or unpaired trajectory for {seed}/{variant}")
    query = queries[Q1]
    packet = path.parent / "observations/chunk_001.npz"
    noise = query["noise"]
    require(query["saved_observation"] == str(packet.relative_to(path.parent))
            and noise["seed"] == trial.paired.derived_seed("flow", trial.TASK, seed, Q1)
            and is_sha256(noise["sha256"]) and noise["shape"] == [1, 50, 75] and noise["dtype"] == "torch.bfloat16",
            f"Invalid Q1 observation or BF16 noise receipt for {seed}/{variant}")
    request, commands, _ = native.load_observation(native.Recording(packet, episode, query), np)
    used = min(START, episode["timesteps"] - START)
    require(used > max(LATE) and matches_commands([actions[i] for i in range(START, START + used)], commands),
            f"Q1 observation does not match its executed command prefix for {seed}/{variant}")
    files = {"episode": path, "trajectory": trace, "q1_packet": packet, "first_query_gate": gate_path,
             "run": protocol_path, "server_receipt": receipt}
    return Capture(episode, queries, request, commands, used, server, {key: sha(file) for key, file in files.items()})


def read_pairs(paired_root, original_root, candidate_receipt, seeds):
    pair_summary = paired_root / "quick_pair_summary.json"
    summary = read_object(pair_summary)
    source_summary = original_root / "same_device_original_summary.json"
    source = read_object(source_summary)
    weights = read_object(candidate_receipt)
    require(summary["schema"] == trial.SCHEMA and summary["task"] == source["task"] == trial.TASK
            and summary["complete"] is source["complete"] is True and summary["variant"] == V6_VARIANT
            and summary["candidate_sha256"] == weights["edited_sha256"] == V6_SHA
            and weights["base_sha256"] == native.SOURCE_SHA and is_sha256(weights["patch_sha256"])
            and summary["original_panel_sha256"] == L4_PANEL_SHA and source["archived_panel_sha256"] == trial.PANEL_SHA,
            "Expected the completed V6 and original same-device Development panels")
    original_rows = {row["seed"]: row for row in source["scenes"]}
    rows = {row["seed"]: row for row in summary["scenes"]}
    require(tuple(summary["requested_seeds"]) == tuple(seed for seed, _ in trial.PANEL)
            and len(rows) == len(summary["scenes"]) == len(original_rows) == len(source["scenes"]) == len(trial.PANEL),
            "Invalid Development scene roster")
    fingerprints = []
    for seed, _ in trial.PANEL:
        path, _ = episodes(captures_root(original_root, seed), trial.TASK)[seed]
        directory = path.parent
        fingerprints.append([seed, sha(path), sha(directory / "trajectory.jsonl"),
                             *(sha(directory / f"observations/chunk_{q:03d}.npz") for q in (0, Q1))])
    require(digest_json(fingerprints) == L4_PANEL_SHA, "Original same-device panel fingerprints differ")

    compiler = {"compiler_receipt_sha256": sha(candidate_receipt), "patch_sha256": weights["patch_sha256"]}
    pairs = []
    for seed in seeds:
        row, original_row = rows[seed], original_rows[seed]
        comparison = paired_root / f"seed{seed}" / "comparison.json"
        require(row == read_object(comparison) and row["status"] == original_row["status"] == "paired"
                and row["source_episode_sha256"] == original_row["candidate_episode_sha256"],
                f"Trial and original panel receipts disagree for {seed}")
        original = read_capture(captures_root(original_root, seed), seed, "original", native.SOURCE_SHA,
                                row["source_episode_sha256"], original_row["source_episode_sha256"])
        edited = read_capture(captures_root(paired_root, seed), seed, V6_VARIANT, V6_SHA,
                              row["candidate_episode_sha256"], row["source_episode_sha256"], compiler)
        common = range(min(len(original.queries), len(edited.queries)))
        identical = [q for q in common if original.queries[q]["input_sha256"] == edited.queries[q]["input_sha256"]]
        scene_fields = ("actual_seed", "setting", "instruction", "instruction_type", "scene_parameters", "step_limit",
                        "initial_head_rgb_sha256")
        require(all(original.episode[k] == edited.episode[k] for k in scene_fields) and 0 in identical
                and identical == row["identical_input_query_indices"] and len(common) == row["matched_common_noise_queries"]
                and all(original.queries[q]["noise"] == edited.queries[q]["noise"] for q in common)
                and all(original.server.get(key) == edited.server.get(key) for key in RUNTIME_FIELDS)
                and original.episode["official_success"] is row["original_success"] is original_row["candidate_success"]
                and edited.episode["official_success"] is row["candidate_success"]
                and [original.episode["timesteps"], edited.episode["timesteps"]] == [row["original_steps"], row["candidate_steps"]],
                f"Seed {seed} does not reproduce the verified L4 pair")
        pairs.append((row, original, edited, sha(comparison)))
    receipts = {"pair_summary_sha256": sha(pair_summary), "same_device_original_summary_sha256": sha(source_summary),
                "candidate_receipt_sha256": compiler["compiler_receipt_sha256"], "original_panel_sha256": L4_PANEL_SHA,
                "candidate_delta_sha256": weights["patch_sha256"]}
    return pairs, receipts


def inference(client, reference, capture):
    noise = capture.queries[Q1]["noise"]
    reference.timed_reset(client, 90.)
    with reference.deadline(120., "fixed-observation original Q1 reply"):
        result = client.infer({**capture.request, "wsp_noise_seed": noise["seed"]})
    commands = np.asarray(result["action"], dtype=np.float32)
    require(result["wsp_noise"] == noise and commands.shape == (START, 14) and np.isfinite(commands).all(),
            "Original Q1 reply differs in BF16 noise fingerprint or command format")
    return commands


def wrist_effect(arms, edited, counterfactual, used):
    def xyz(arm, commands, columns):
        return 1000 * np.asarray([(arm.forward(q)[0] @ arm.tcp_offset)[:3, 3] for q in commands[:used, columns]])

    left_v6 = xyz(arms["left"], edited, slice(0, 6))[:, 2]
    left_original = xyz(arms["left"], counterfactual, slice(0, 6))[:, 2]
    relative_v6, relative_original = left_v6[LATE] - left_v6[0], left_original[LATE] - left_original[0]
    right = np.linalg.norm(xyz(arms["right"], edited, slice(7, 13))
                           - xyz(arms["right"], counterfactual, slice(7, 13)), axis=1)
    return {"absolute_action_indices": [START + i for i in LATE], "relative_height_anchor_action": START,
            "v6_left_z_mm": left_v6[LATE].tolist(), "original_on_v6_left_z_mm": left_original[LATE].tolist(),
            "v6_left_z_change_from_first_mm": relative_v6.tolist(),
            "original_on_v6_left_z_change_from_first_mm": relative_original.tolist(),
            "mean_v6_minus_original_left_z_change_mm": float(np.mean(relative_v6 - relative_original)),
            "v6_minus_original_left_z_per_executed_action_mm": (left_v6 - left_original).tolist(),
            "right_tcp_guard_mm": GUARD_MM, "right_tcp_first_action_distance_mm": float(right[0]),
            "right_tcp_distance_at_reported_actions_mm": right[LATE].tolist(),
            "right_tcp_max_through_reported_actions_mm": float(right[:max(LATE) + 1].max()),
            "right_tcp_max_over_executed_actions_mm": float(right.max()),
            "right_tcp_guard_passes_over_executed_actions": bool(right.max() <= GUARD_MM)}


def run(args):
    seeds = DISCOVERY + (HOLD_BACK if args.include_holdback else ())
    pairs, receipts = read_pairs(args.paired_root, args.original_root, args.candidate_receipt, seeds)
    urdf = args.runtime_root / URDF
    arms = arms_from_urdf(urdf)
    reference = trial.paired.load_phase1(trial.locked.WSP / "phase1/phase1_eval.py")
    sys.path.insert(0, str(args.runtime_root / "lingbot-vla"))
    from deploy.websocket_client_policy import WebsocketClientPolicy

    require(not args.output_dir.exists(), "Choose a new counterfactual output directory")
    with reference.deadline(90., "connect to existing original policy"):
        client = WebsocketClientPolicy(host="127.0.0.1", port=args.port)
    try:
        server = client.get_server_metadata()
        require(server["variant"] == "original" and server["model_sha256"] == native.SOURCE_SHA
                and all(server.get(key) == original.server.get(key) for _, original, _, _ in pairs for key in RUNTIME_FIELDS),
                "Live service must match the archived L4 original model, runtime and BF16 replay protocol")
        _, control, _, _ = next(pair for pair in pairs if pair[0]["seed"] == 3300032)
        require(inference(client, reference, control).tobytes() == control.commands.tobytes(),
                "Live original did not reproduce the full archived original Q1 control")
        args.output_dir.mkdir(parents=True)
        scenes = []
        for row, original, edited, pair_sha in pairs:
            original_on_v6 = inference(client, reference, edited)
            if original.queries[Q1]["input_sha256"] == edited.queries[Q1]["input_sha256"]:
                require(original_on_v6.tobytes() == original.commands.tobytes(), "Identical original Q1 replays differ")
            file = args.output_dir / f"{row['seed']}_q1_actions.npz"
            np.savez_compressed(file, v6_recorded=edited.commands, original_on_v6=original_on_v6,
                                original_recorded=original.commands)
            scenes.append({**row, "asset": edited.episode["scene_parameters"]["{A}"],
                           "optional_asset_holdback": row["seed"] in HOLD_BACK,
                           "comparison_sha256": pair_sha, "original_source_sha256": original.hashes,
                           "v6_source_sha256": edited.hashes, "v6_q1_input_sha256": edited.queries[Q1]["input_sha256"],
                           "q1_bf16_noise": edited.queries[Q1]["noise"], "v6_q1_executed_commands": edited.used,
                           "actions_file": file.name, "actions_sha256": sha(file),
                           "command_forward_kinematics": wrist_effect(arms, edited.commands, original_on_v6, edited.used)})
    finally:
        client._ws.close()
    report = {"schema": "wsp-alarmclock-v6-q1-original-counterfactual-v1", "task": trial.TASK, "query_index": Q1,
              "scope": "Original on fixed V6 inputs. Metrics are commanded wrist FK, with no counterfactual simulation.",
              "original_sha256": native.SOURCE_SHA, "edited_sha256": V6_SHA, "live_original_server": server,
              "urdf_sha256": sha(urdf), "probe_sha256": sha(Path(__file__).resolve()), "receipts": receipts,
              "original_q1_exact_control": {"seed": 3300032, "packet_sha256": control.hashes["q1_packet"],
                                            "full_commands_byte_exact": True}, "scenes": scenes}
    report["content_sha256"] = digest_json(report)
    write_report(report, args.output_dir / "counterfactual.json")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("runtime-root", "paired-root", "original-root", "output-dir"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--candidate-receipt", type=Path)
    parser.add_argument("--port", type=int, default=8040)
    parser.add_argument("--include-holdback", action="store_true")
    args = parser.parse_args()
    if not 0 < args.port < 65536:
        parser.error("--port must name the existing original service")
    if args.candidate_receipt is None:
        args.candidate_receipt = args.paired_root.parent / "weights/candidate_receipt.json"
    report = run(args)
    print(json.dumps({"report": str(args.output_dir / "counterfactual.json"), "scenes": len(report["scenes"]),
                      "content_sha256": report["content_sha256"]}, ensure_ascii=False))
