#!/usr/bin/env python3
"""Capture per-camera final vision tokens for byte-matched bottle Q2 inputs."""

import argparse
from pathlib import Path
import subprocess
import time

import numpy as np

from audit_capture import audit, audit_development, replay
from capture_bottle_phase_replays import BOTTLE_TASKS, ORIGINAL_N, reserve_lane
from probe_phase import original_policy
from summarize import read_object, require, write_report


def await_safe_replay(args):
    deadline = time.monotonic() + 2700
    marker_names = ("bottle_observed_seed_recapture.pid", "bottle_targeted_visual_probe.pid") if args.observed_seed_replay else (
        "bottle_phase_replay.pid", "bottle_visual_probe.pid")
    replay_marker, probe_marker = marker_names
    reserve_lane(args.lingbot_root.parent, deadline, probe_marker)
    ready = args.capture / "matched_queries.json"
    while time.monotonic() < deadline:
        marker = args.capture.parent / replay_marker
        if marker.is_file():
            stat = Path("/proc") / marker.read_text().strip() / "stat"
            try:
                active = stat.read_text().rsplit(")", 1)[1].split()[0] != "Z"
            except FileNotFoundError:
                active = False
            if not active:
                require(ready.is_file(), "Preserve the stopped bottle recapture before probing")
                free = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True)
                if int(free.strip()) >= 16000:
                    return
        time.sleep(10)
    raise TimeoutError("Bottle recapture or existing GPU work is still active")


def vision_recording(module, _inputs, kwargs, output):
    grid = kwargs["grid_thw"]
    views = ("cam_high", "cam_left_wrist", "cam_right_wrist")
    require(tuple(replay.CAMERAS) == views and tuple(grid.shape) == (3, 3),
            "Unexpected native camera order or visual grid")
    counts = (grid.prod(-1) // module.spatial_merge_size ** 2).tolist()
    require(counts == [64, 64, 64] and tuple(output.shape) == (192, 2048),
            "The captured Qwen2.5-VL output differs from the pinned deployment")
    vectors = replay.tensor_array(output).reshape(3, 64, 2048)
    require(np.isfinite(vectors).all(), "Non-finite original visual token")
    return {"views": views, "grid": grid.detach().cpu().tolist(), "dtype": str(output.dtype),
            "tokens": vectors.copy()}


def probe_inputs(args):
    if args.original is not None:
        return audit(args.original, args.capture, list(BOTTLE_TASKS))

    receipt = read_object(args.capture / "collection_receipt.json")
    require(receipt["complete"] is True and receipt["run_seed"] == args.development_run_seed
            and receipt["task"] == args.task and receipt["committed"] == receipt["first_batch_target"],
            "A complete original Development collection is required")
    evidence, verified = audit_development(args.capture, [args.task], args.development_run_seed)
    require(evidence == read_object(args.capture / "native_input_audit.json")
            and len(evidence["episodes"]) == receipt["committed"]
            and len(verified) == receipt["audited_queries"] > 0,
            "Independently recomputed Development query audit differs from the collection")
    return evidence, verified


def reserve_development_probe(args, marker_name="bottle_development_visual_probe.pid"):
    deadline = time.monotonic() + 2700
    reserve_lane(args.lingbot_root.resolve().parent, deadline, marker_name)
    while time.monotonic() < deadline:
        free = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True)
        if int(free.strip()) >= 16000:
            return
        time.sleep(10)
    raise TimeoutError("Existing GPU work still retains the Development activation workspace")


def run(args):
    import torch

    evidence, verified = probe_inputs(args)
    args.output.mkdir(exist_ok=False)
    write_report(evidence, args.output / "native_input_audit.json")
    if args.original is not None:
        require(len(evidence["episodes"]) == ORIGINAL_N * len(BOTTLE_TASKS)
                and evidence["saved_queries"] > 0 and evidence["exact_queries"] == evidence["saved_queries"],
                "Preserve the recapture audit and resolve mismatches before collecting visual activations")
    q2 = sorted(key for key in verified if key[-1] == 2)
    require(q2, "A recorded Q2 is required to examine empty closure")
    if args.development_run_seed is not None:
        reserve_development_probe(args)
    server, device, revision = original_policy(args.lingbot_root, args.checkpoint, torch)
    visual = server.vla.model.qwenvl_with_expert.qwenvl.visual
    entries = []
    for key in q2:
        task, seed, query = key
        record = verified[key]
        observation = replay.load_observation(record, np)
        calls = []

        def hook(module, inputs, kwargs, output):
            calls.append(vision_recording(module, inputs, kwargs, output))

        handle = visual.register_forward_hook(hook, with_kwargs=True)
        try:
            actions, _ = replay.replay_once(server, record, observation, (), torch, np, device, False)
        finally:
            handle.remove()
        require(len(calls) == 1 and actions.tobytes() == observation[1].tobytes(),
                f"Visual recording did not exactly replay {task}/{seed}/{query}")
        capture = calls[0]
        path = args.output / f"{task}_{seed}_q{query}.npz"
        with path.open("xb") as stream:
            np.savez_compressed(stream, view=np.asarray(capture["views"]), tokens=capture["tokens"],
                                mean_pooled=capture["tokens"].mean(axis=1, dtype=np.float32))
        entries.append({"task": task, "seed": seed, "query": query, "official_success": record.episode["official_success"],
                        "left_gripper_in_state": float(observation[0]["observation.state"][6]),
                        "right_gripper_in_state": float(observation[0]["observation.state"][13]),
                        "input_sha256": record.query["input_sha256"], "noise_sha256": record.query["noise"]["sha256"],
                        "view_order": capture["views"], "grid": capture["grid"], "dtype": capture["dtype"],
                        "path": path.name, "sha256": replay.hash_file(path)})
        print("Verified native vision tokens", task, seed, query, flush=True)
    write_report({"schema": "wsp-bottle-original-q2-vision-v1", "lingbot_revision": revision,
                  "development_run_seed": args.development_run_seed,
                  "device": torch.cuda.get_device_name(device), "records": entries},
                 args.output / "visual_token_manifest.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--original", type=Path)
    mode.add_argument("--development-run-seed", type=int)
    for key in ("capture", "lingbot-root", "checkpoint", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--task", choices=BOTTLE_TASKS)
    parser.add_argument("--after-recapture", action="store_true")
    parser.add_argument("--observed-seed-replay", action="store_true",
                        help="Wait on the isolated known-seed bottle replay instead of the sequential replay")
    args = parser.parse_args()
    if (args.original is not None and args.task is not None) or (
            args.development_run_seed is not None and args.task is None):
        parser.error("--task is required only with --development-run-seed")
    if args.development_run_seed is not None and (args.after_recapture or args.observed_seed_replay):
        parser.error("A Development probe uses its completed collection receipt")
    if args.after_recapture:
        await_safe_replay(args)
    run(args)
