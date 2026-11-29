#!/usr/bin/env python3
"""Replay the V3 readout components on paired native Q5/Q6 Mug inputs."""

import argparse
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from hammer_kinematics import RightArm
from stage_hanging_mug_v3_ablation import GROUPS, V3_MODEL_SHA, V3_PATCH_SHA, v3_readout_words
from summarize import CHECKPOINT_SHA, read_object, require, write_report

import replay_probe as native


SOURCE_SHA = "3acf00abd282e1bdff5d34fdab91519418eadda78f5dc5d43eba85d7adc57bcd"
CAPTURE_SCHEMA = "wsp-observed-mug-q6-recapture-v1"
COMPONENTS = ("original", "v3", *GROUPS)
CHANNELS = tuple(c for group in GROUPS.values() for c in group)


def same_gpu(actual, expected):
    return str(actual).lower().removeprefix("gpu-") == str(expected).lower().removeprefix("gpu-")


def capture_record(root, item, seed, chunk, origin, expected_gpu):
    path = (root / item["packet"]).resolve(strict=True)
    receipt_path = (root / item["receipt"]).resolve(strict=True)
    require(path.is_relative_to(root) and receipt_path.is_relative_to(root), "Capture path escaped its root")
    receipt = read_object(receipt_path)
    episode, query, server = (receipt[k] for k in ("episode", "query", "original_server"))
    expected = origin[f"q{chunk}"]
    require(episode["task"] == "hanging_mug" and episode["actual_seed"] == seed
            and receipt["scored_on_capture_runtime"] is False
            and receipt["source_episode_sha256"] == origin["artifact_sha256"]["episode.json"]
            and server["model_sha256"] == CHECKPOINT_SHA and same_gpu(server["gpu_uuid"], expected_gpu)
            and query["chunk_index"] == chunk and query["timestep"] == chunk * native.ACTION_STEPS
            and query["input_sha256"] == expected["input_sha256"] and query["noise"] == expected["noise"]
            and (receipt_path.parent / receipt["packet"]).resolve(strict=True) == path
            and native.hash_file(path) == item["packet_sha256"] == receipt["packet_sha256"],
            "Packet, original episode or noise receipt differs")
    record = native.Recording(path, episode, query)
    observation = native.load_observation(record, np)
    returns_hash = item.get("returned_50_f32_sha256", item.get("fresh_returned_50_f32_sha256"))
    require(hashlib.sha256(observation[1].astype("<f4", copy=False).tobytes()).hexdigest() == returns_hash,
            "Saved original actions differ from their receipt")
    return record, observation


def inputs(root, source_path):
    require(native.hash_file(source_path) == SOURCE_SHA, "Unrecognized observed development panel")
    source = read_object(source_path)
    capture = read_object(root / "mug_q6_capture.json")
    cases = {row["seed"]: row for row in source["cases"]}
    rows = {row["seed"]: row for row in capture["results"]}
    require(capture["schema"] == CAPTURE_SCHEMA and capture["complete"] is True
            and capture["source_receipt_sha256"] == SOURCE_SHA and len(rows) == len(cases) == len(capture["results"]) == 2
            and rows.keys() == cases.keys(), "The two-case Mug capture is incomplete or differs")
    gpu = source["public_l4_gpu_uuid"]
    packets = []
    for seed, row in rows.items():
        require(row["status"] == "captured" and row["fresh_official_success"] is None
                and row["fresh_executed_action_indices"] == [300, 301], "Wrong scope of source capture")
        packets.extend(capture_record(root, item, seed, chunk, cases[seed], gpu)
                       for chunk, item in ((5, row["q5_from_same_official_prefix"]), (6, row)))
    return packets, gpu


def masks(columns):
    return {"original": np.zeros(columns.shape, dtype=bool), "v3": np.ones(columns.shape, dtype=bool),
            **{name: np.isin(columns, group) for name, group in GROUPS.items()}}


@contextmanager
def readout_arm(weight, positions, changes, mask, torch):
    """Install exact BF16 endpoints on a private model and restore on every exit."""
    require(weight.dtype == torch.bfloat16 and weight.is_contiguous(), "Expected the native BF16 projection")
    flat = weight.detach().view(-1)
    index = torch.as_tensor(positions[mask], dtype=torch.long, device=flat.device)
    before = flat.index_select(0, index)
    expected, edited = (torch.from_numpy(changes[field][mask].copy().view("<f4")).to(flat)
                        for field in ("base_bits", "edited_bits"))
    require(torch.equal(before.view(torch.int16), expected.view(torch.int16)), "Original readout words differ")
    try:
        with torch.no_grad():
            flat.index_copy_(0, index, edited)
        yield
    finally:
        with torch.no_grad():
            flat.index_copy_(0, index, before)
        require(torch.equal(flat.index_select(0, index).view(torch.int16), before.view(torch.int16)),
                "Could not restore original readout words")


def replay(args, packets, gpu, patch):
    source = (args.runtime / "lingbot-vla").resolve(strict=True)
    device_uuids = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"],
                                           text=True).splitlines()
    require(len(device_uuids) == 1 and same_gpu(device_uuids[0].strip(), gpu), "Expected the captured physical L4")
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    require(revision == native.LINGBOT_REVISION
            and all(native.hash_file(source / name) == digest for name, digest in native.SOURCE_FILES.items()),
            "Expected the pinned LingBot policy implementation")
    native.verify_checkpoint(args.checkpoint, CHECKPOINT_SHA)
    os.environ.update(QWEN25_PATH=str(args.runtime / "Qwen2.5-VL-3B-Instruct"),
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    sys.path.insert(0, str(source))
    os.chdir(source)
    import torch
    from deploy.lingbot_robotwin_policy_rep import QwenPiServer

    device = torch.cuda.current_device()
    server = QwenPiServer(str(args.checkpoint), use_length=native.ACTION_STEPS, chunk_ret=True)
    projection = server.vla.model.action_out_proj
    shape, positions, _, columns, changes = patch
    require(tuple(projection.weight.shape) == shape, "Wrong native projection shape")
    masks_by_arm = masks(columns)
    vectors, rows = {}, []
    arm = RightArm(args.runtime / "RoboTwin/assets/embodiments/aloha-agilex/urdf/arx5_description_isaac.urdf")
    for record, observation in packets:
        key = f"{record.key[0]}_q{record.key[1]}"
        rows.append({"seed": record.key[0], "query": record.key[1], "input_sha256": record.query["input_sha256"],
                     "noise": record.query["noise"], "packet_sha256": native.hash_file(record.path)})
        for label in COMPONENTS:
            activations = []

            def read_channels(_module, terms):
                activations.append(native.tensor_array(terms[0][0][:, list(CHANNELS)]))

            hook = projection.register_forward_pre_hook(read_channels)
            try:
                with readout_arm(projection.weight, positions, changes, masks_by_arm[label], torch):
                    actions, _ = native.replay_once(server, record, observation, (), torch, np, device, False)
            finally:
                hook.remove()
            if label == "original":
                require(actions.tobytes() == observation[1].tobytes(), "Original fixed-input commands did not reproduce")
            hidden = np.stack(activations)
            require(hidden.shape == (native.DENOISE_STEPS, native.ACTION_STEPS, len(CHANNELS))
                    and np.isfinite(hidden).all(), "Incomplete readout activations")
            tcp = np.asarray([1000 * (arm.forward(q)[0] @ arm.tcp_offset)[:3, 3] for q in actions[:, 7:13]])
            vectors.update({f"{key}_{label}_commands": actions, f"{key}_{label}_commanded_tcp_mm": tcp,
                            f"{key}_{label}_readout_inputs": hidden})
    return vectors, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("preview", "replay"))
    for name in ("capture-root", "source-receipt", "v3-delta", "output"):
        parser.add_argument(f"--{name}", type=lambda s: Path(s).resolve(), required=True)
    for name in ("runtime", "checkpoint"):
        parser.add_argument(f"--{name}", type=lambda s: Path(s).resolve())
    args = parser.parse_args()
    require(not args.output.exists(), "Choose a new replay output directory")
    packets, gpu = inputs(args.capture_root, args.source_receipt)
    patch = v3_readout_words(args.v3_delta)
    plan = {"schema": "wsp-mug-v3-component-replay-v1", "original_sha256": CHECKPOINT_SHA,
            "full_v3_sha256": V3_MODEL_SHA, "source_patch_sha256": V3_PATCH_SHA,
            "scope": "Fixed observed development observations. Commands and FK; no new simulation outcome.",
            "arms": list(COMPONENTS), "readout_channels": CHANNELS, "packet_count": len(packets),
            "gpu_forward_calls": 0, "new_official_outcomes": 0}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".mug-v3-replay-", dir=args.output.parent) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        if args.mode == "replay":
            require(args.runtime is not None and args.checkpoint is not None, "Supply the native runtime and checkpoint")
            vectors, rows = replay(args, packets, gpu, patch)
            path = stage / "vectors.npz"
            np.savez_compressed(path, **vectors)
            plan.update(packets=rows, gpu_forward_calls=len(packets) * len(COMPONENTS),
                        vectors_sha256=native.hash_file(path))
        write_report(plan, stage / "replay.json")
        stage.rename(args.output)


if __name__ == "__main__":
    main()
