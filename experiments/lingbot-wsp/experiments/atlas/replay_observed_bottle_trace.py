#!/usr/bin/env python3
"""Recover native query packets for an already scored original bottle scene."""

import argparse
from pathlib import Path
import random
import time

import numpy as np

from audit_capture import matches_commands, timeline
from capture_bottle_phase_replays import BOTTLE_TASKS, reserve_lane
from precheck_scene import input_digests
import run_baseline as baseline
from summarize import read_object, require, write_report


VIEWS = (("cam_high", "head_camera"), ("cam_left_wrist", "left_camera"), ("cam_right_wrist", "right_camera"))
MARKER = "bottle_observed_trace_replay.pid"
SCHEMA = "wsp-observed-bottle-native-trace-diagnostic-v1"


def native_packet(env, episode, query):
    observation = env.get_obs()
    cameras = observation["observation"]
    packet = {
        f"observation.images.{view}": cameras[camera]["rgb"]
        for view, camera in VIEWS
    }
    packet.update({
        "observation.state": observation["joint_action"]["vector"],
        "task": episode["instruction"],
        "wsp_noise_seed": baseline.paired.derived_seed("flow", episode["task"], episode["actual_seed"], query),
    })
    return packet


def save_packet(path, packet, commands, seed, query):
    with path.open("xb") as stream:
        np.savez_compressed(
            stream, **{view: packet["observation.images." + view] for view, _ in VIEWS},
            state=packet["observation.state"], task=np.asarray(packet["task"]), actual_seed=seed,
            chunk_index=query, noise_seed=packet["wsp_noise_seed"], action=commands,
        )
    return baseline.paired.hash_file(path)


def replay(cli):
    runtime = cli.runtime_root.resolve()
    atlas = runtime / "failure_atlas"
    out = cli.output_dir.resolve()
    runs = atlas / "runs"
    require(not out.is_relative_to(runs) and not runs.is_relative_to(out),
            "Use a diagnostic directory separate from the official results")
    tracked = runs / cli.task
    scenes = sorted((tracked / cli.task / "rollouts").glob("*/episode.json"))
    scene, = [p for p in scenes if f"_seed{cli.actual_seed}_" in p.parent.name]
    episode = read_object(scene)
    require(episode["task"] == cli.task and episode["actual_seed"] == cli.actual_seed
            and type(episode["official_success"]) is bool, "Target needs an already scored original scene")
    index = episode["episode_index"]
    require(scenes[index] == scene, "Original episode index differs")
    queries, actions = timeline(scene)
    limit = min(cli.max_query + 1, episode["policy_queries"])
    require(limit > 0 and set(range(limit)) <= queries.keys(), "Missing original policy query receipt")

    cli.lingbot_root = runtime / "lingbot-vla"
    cli.robotwin_root = runtime / "RoboTwin"
    cli.tasks = [cli.task]
    cli.setting = "demo_randomized"
    cli.instruction_type = "unseen"
    cli.seed = episode["run_seed"]
    cli.episodes = baseline.TARGET_EPISODES
    cli.host = "127.0.0.1"
    cli.port = 8040
    cli.inference_timeout = 180
    ref = baseline.paired.load_phase1(baseline.WSP / "phase1/phase1_eval.py")
    cli.checkpoint_revision = ref.CHECKPOINT_REVISION
    expected_protocol = read_object(tracked / "run.json")["protocol"]
    require(all(expected_protocol.get(k) == v for k, v in ref.run_protocol(cli).items()),
            "The diagnostic environment differs from the frozen evaluation")
    controller = atlas / "bottle_native_trace_controller"
    controller.mkdir(exist_ok=True)
    with ref.run_lock(controller):
        marker = atlas / MARKER
        if marker.is_file():
            pid = int(marker.read_text())
            try:
                argv = (Path("/proc") / str(pid) / "cmdline").read_bytes().split(b"\0")
            except FileNotFoundError:
                argv = ()
            require(not any(arg.endswith(b"/replay_observed_bottle_trace.py") for arg in argv),
                    "Another original trace diagnostic is active")
            marker.unlink()
        reserve_lane(runtime, time.monotonic() + 900, MARKER)
        out.mkdir(parents=True, exist_ok=False)
        evaluator, client_type = ref.load_evaluator(cli)
        cfg, _ = ref.task_config(evaluator, cli, cli.task)
        cfg["eval_mode"] = True
        env = evaluator.class_decorator(cli.task)
        run_diagnostic(cli, ref, env, cfg, client_type, episode, scene, queries, actions, limit, out)


def run_diagnostic(cli, ref, env, cfg, client_type, episode, original, queries, actions, limit, out):
    results = []
    connection = None
    ready = False
    complete = False
    setup_python_seed = baseline.paired.derived_seed("scene-python", episode["task"], episode["actual_seed"])
    try:
        random.seed(setup_python_seed)
        env.setup_demo(now_ep_num=episode["episode_index"], seed=episode["actual_seed"], is_test=True, **cfg)
        ready = True
        env.set_instruction(instruction=episode["instruction"])
        for q in range(limit):
            record = queries[q]
            packet = native_packet(env, episode, q)
            observed_hashes = input_digests(packet)
            mismatched = [key for key, value in observed_hashes.items() if record["input_sha256"].get(key) != value]
            entry = {"query": q, "input_matches_original": not mismatched, "mismatched_channels": mismatched,
                     "input_sha256": observed_hashes, "original_input_sha256": record["input_sha256"]}
            results.append(entry)
            require(not mismatched, f"Original native observation differs for query {q}: {mismatched}")
            if connection is None:
                connection = client_type(host=cli.host, port=cli.port)
                expected = {**baseline.paired.artifact_identity("original", baseline.paired.SOURCE_SHA),
                            "lingbot_commit": ref.LINGBOT_REVISION, "policy_precision": "bfloat16"}
                observed = connection.get_server_metadata()
                require(all(observed.get(k) == value for k, value in expected.items()), "Policy server is not the original")
                ref.timed_reset(connection, cli.inference_timeout)
            first = record["timestep"]
            last = min(first + 50, episode["timesteps"])
            prefix = [actions[step] for step in range(first, last)]
            with ref.deadline(cli.inference_timeout, "original-model response to a trace-verified observation"):
                response = connection.infer(packet)
            require(response["wsp_noise"] == record["noise"], f"Original BF16 initial noise differs for query {q}")
            commands = np.asarray(response["action"], dtype=np.float32)
            require(commands.shape == (50, 14) and matches_commands(prefix, commands),
                    f"Original executed command bytes differ for query {q}")
            snapshot = out / f"chunk_{q:03d}.npz"
            entry.update({
                "noise_sha256": response["wsp_noise"]["sha256"], "executed_command_bytes_match": True,
                "captured_commands": len(prefix), "full_chunk_source": "same-original-model replay",
                "snapshot_sha256": save_packet(snapshot, packet, commands, episode["actual_seed"], q),
            })
            for offset in range(len(prefix)):
                require(env.take_action_cnt == first + offset, "Original verified action index differs")
                env.take_action(commands[offset])
            require(env.take_action_cnt == last, f"Simulator did not apply the full verified prefix for query {q}")
            entry["replayed_actions"] = len(prefix)
        complete = True
    finally:
        try:
            if connection is not None:
                connection._ws.close()
            if ready:
                env.close_env(clear_cache=True)
        finally:
            write_report({
                "schema": SCHEMA, "task": episode["task"], "original_seed": episode["actual_seed"],
                "source_episode_sha256": baseline.paired.hash_file(original), "new_official_scores": 0,
                "original_expert_receipt_reused": True, "verified_action_replay_complete": complete,
                "setup_python_seed": setup_python_seed, "queries": results,
            }, out / "native_trace_receipt.json")
    print(f"Verified {len(results)} original query packets and executed-action prefixes", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-root", type=Path, required=True)
    parser.add_argument("--task", choices=BOTTLE_TASKS, required=True)
    parser.add_argument("--actual-seed", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-query", type=int, choices=range(4), default=3)
    replay(parser.parse_args())
