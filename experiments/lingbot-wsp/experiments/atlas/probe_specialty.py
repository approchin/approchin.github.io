#!/usr/bin/env python3
"""Collect audited last-expert activations for fixed, replayed hammer queries."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase2"))
import replay_probe as replay


def recordings(path):
    result = {}
    for metadata in sorted((path / "beat_block_hammer/rollouts").glob("*/episode.json")):
        episode = replay.load_json(metadata)
        with (metadata.parent / "trajectory.jsonl").open() as stream:
            for text in stream:
                row = json.loads(text)
                if row["event"] != "paired_query" or row["chunk_index"] not in (1, 2):
                    continue
                query = row["chunk_index"]
                result[(episode["actual_seed"], query)] = replay.Recording(
                    metadata.parent / f"observations/chunk_{query:03d}.npz", episode, row)
    return result


def compare_inputs(reference, captured):
    if reference.episode["instruction"] != captured.episode["instruction"]:
        return False
    return all(reference.query[key] == captured.query[key] for key in ("input_sha256", "noise"))


def write_from_recipe(args, server, captured, report, device):
    from hammer_write import calibrate

    deadline = time.monotonic() + args.wait_recipe_seconds
    while not args.recipe.exists() and time.monotonic() < deadline:
        time.sleep(4)
    calibrate(server, captured, report, args.output, args.kinematics, args.recipe, device)


def run(args):
    import torch

    baseline = recordings(args.original)
    captured = recordings(args.capture)
    wanted = [(seed, query) for seed in range(3200000, 3200004) for query in (1, 2)]
    if not set(wanted) <= set(captured) or not set(wanted) <= set(baseline):
        raise ValueError("The four original development scenes must contain both requested frame anchors")
    matched = {key: compare_inputs(baseline[key], captured[key]) for key in wanted}
    if not matched[(3200000, 2)]:
        raise ValueError("The target replay does not match the original recorded camera, state, prompt and initial noise")
    args.output.mkdir(parents=True, exist_ok=True)
    procedure = args.lingbot_root.resolve()
    revision = subprocess.check_output(["git", "-C", str(procedure), "rev-parse", "HEAD"], text=True).strip()
    if revision != replay.LINGBOT_REVISION or any(replay.hash_file(procedure / name) != expected
                                                  for name, expected in replay.SOURCE_FILES.items()):
        raise ValueError("The replay model or action normalization differs from the official release")
    official = replay.load_json(args.frozen_receipt)
    model_path = args.checkpoint / "model.safetensors"
    if (official["files"][model_path.name]["sha256"] != replay.SOURCE_SHA
            or model_path.stat().st_size != official["files"][model_path.name]["bytes"]
            or model_path.stat().st_mode & 0o222):
        raise ValueError("Probe requires the frozen official original checkpoint")
    processor = procedure.parent / "Qwen2.5-VL-3B-Instruct"
    os.environ.update(QWEN25_PATH=str(processor), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    sys.path.insert(0, str(procedure))
    os.chdir(procedure)
    from deploy.lingbot_robotwin_policy_rep import QwenPiServer

    device = torch.cuda.current_device()
    server = QwenPiServer(str(args.checkpoint), use_length=50, chunk_ret=True)
    if args.reuse_probe:
        retained = replay.load_json(args.output / "probe_manifest.json")
        report = retained["recordings"]
        if (retained["original_sha256"] != replay.SOURCE_SHA or retained["lingbot_revision"] != revision
                or [(x["seed"], x["query"]) for x in report] != wanted
                or not all(x["action_replay_exact"] and x["original_input_matched"] == matched[x["seed"], x["query"]]
                           for x in report)):
            raise ValueError("The stored fixed-input probe does not match this original reference")
        write_from_recipe(args, server, captured, report, device)
        return
    model = server.vla.model
    expert = model.qwenvl_with_expert.qwen_expert.model
    last = expert.layers[35].mlp
    report = []
    for key in wanted:
        row = captured[key]
        inputs = replay.load_observation(row, np)
        arrays = {name: [] for name in ("gate_input", "down_input", "head_input")}

        def hook(label, count, prefix):
            def capture(_module, call_inputs):
                value = replay.tensor_array(call_inputs[0])
                if value.shape[0] != 1 or value.shape[1] != count:
                    raise ValueError(f"Unexpected expert tokens for {label}: {value.shape}")
                arrays[label].append(value[0, prefix:prefix + 8, :].copy())
            return capture

        handles = [last.gate_proj.register_forward_pre_hook(hook("gate_input", 51, 1)),
                   last.down_proj.register_forward_pre_hook(hook("down_input", 51, 1)),
                   model.action_out_proj.register_forward_pre_hook(hook("head_input", 50, 0))]
        try:
            action, _ = replay.replay_once(server, row, inputs, (), torch, np, device, False)
        finally:
            for handle in handles:
                handle.remove()
        if action.tobytes() != inputs[1].tobytes():
            raise ValueError(f"Fixed-input original actions did not match the captured rollout: {key}")
        expected = {"gate_input": 768, "down_input": 2752, "head_input": 768}
        converted = {name: np.asarray(value, dtype=np.float32) for name, value in arrays.items() if value}
        if any(converted[name].shape != (10, 8, width) for name, width in expected.items()):
            raise ValueError(f"Incomplete action-expert probe at {key}")
        target = args.output / f"seed{key[0]}_q{key[1]}.npz"
        with target.with_suffix(".part").open("wb") as stream:
            np.savez_compressed(stream, **converted, action=action)
        target.with_suffix(".part").replace(target)
        report.append({"seed": key[0], "query": key[1], "original_input_matched": matched[key],
                       "action_replay_exact": True, "artifact": target.name,
                       "arm": row.episode["scene_parameters"].get("{a}"), "success": row.episode["official_success"]})
        print(f"fixed hammer signal {key}: original input match {matched[key]}, actions byte-identical", flush=True)
    (args.output / "probe_manifest.json").write_text(json.dumps({"original_sha256": replay.SOURCE_SHA,
        "lingbot_revision": revision, "recordings": report, "scope": "development-only single-scene intervention"}, indent=2) + "\n")
    if args.kinematics is not None:
        write_from_recipe(args, server, captured, report, device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("lingbot-root", "original", "capture", "checkpoint", "frozen-receipt", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--kinematics", type=Path)
    parser.add_argument("--recipe", type=Path)
    parser.add_argument("--wait-recipe-seconds", type=int, default=0)
    parser.add_argument("--reuse-probe", action="store_true")
    args = parser.parse_args()
    if (args.kinematics is None) != (args.recipe is None):
        parser.error("Provide both the actual kinematics and Astra recipe to calibrate a write")
    if args.reuse_probe and args.kinematics is None:
        parser.error("Resuming a write requires a completed recipe and actual kinematics")
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.resolve())
    run(args)
