#!/usr/bin/env python3
"""Replay verified development inputs and isolate edits to the action readout."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase2"))
import replay_probe as replay


HEAD = "model.action_out_proj.weight"
V2_SHA = "ef0dd7490c5af70d633cee418fd6df96d80f00e2cab9fb64a949e6bc184d7f74"
ROWS = (8, 9)


def read_head(path):
    from safetensors import safe_open

    with safe_open(str(path / "model.safetensors"), framework="np") as weights:
        head = weights.get_tensor(HEAD)
    if not (head.shape == (75, 768) and head.dtype == np.float32 and np.isfinite(head).all()):
        raise ValueError(f"Invalid action projection in {path}")
    return head


def read_frames(manifest):
    data = replay.load_json(manifest)
    for task, run in data["captures"].items():
        branch = Path(run["collected_run"])
        directory = Path(run["case_dir"])
        protocol = replay.load_json(branch / "run.json")["protocol"]
        metadata = replay.load_json(directory / "episode.json")
        digest = {"original": replay.SOURCE_SHA, "astra_v2": V2_SHA}[run["arm"]]
        if (not run["initial_exact"] or protocol["split"] != "dev" or protocol["run_seed"] != 1
                or protocol["arm"]["model_sha256"] != digest or protocol["lingbot_git"] != replay.LINGBOT_REVISION
                or not protocol["save_dev_observations"] or metadata["task"] != task
                or metadata["actual_seed"] != run["seed"] or not metadata["official_success"]
                or run["role"] not in ("keep", "regression", "check")):
            raise ValueError(f"Ineligible development episode for {task}")
        with (directory / "trajectory.jsonl").open() as stream:
            queries = [row for line in stream if (row := json.loads(line))["event"] == "paired_query"]
        if len(queries) != metadata["policy_queries"] or not queries:
            raise ValueError(f"Missing saved policy inputs for {task}")
        # Reserve one chunk per episode to check transfer within the recorded trajectory.
        # Weight selection in regressions uses the late phase and the shared initial input.
        last = len(queries) - 1
        check_chunk = max(0, last - 1) if run["role"] == "regression" else last // 2
        indices = sorted({0, *range(max(0, last - 2), last + 1)}) if run["role"] == "regression" else range(last + 1)
        for index in indices:
            query = queries[index]
            snapshot = f"observations/chunk_{index:03d}.npz"
            if (query["chunk_index"] != index or query["timestep"] != 50 * index
                    or query["saved_observation"] != snapshot):
                raise ValueError(f"Unexpected saved observation for {task}:{index}")
            record = replay.Recording(directory / snapshot, metadata, query)
            row = {"task": task, "role": run["role"], "owner": run["arm"], "seed": run["seed"],
                   "chunk": index, "fit": run["role"] != "check" and (last == 0 or index != check_chunk),
                   "valid_tokens": min(50, metadata["timesteps"] - 50 * index)}
            yield row, record, replay.load_observation(record, np)


def run(args):
    import torch

    source = args.lingbot_root.resolve()
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if revision != replay.LINGBOT_REVISION or any(replay.hash_file(source / name) != digest
                                                   for name, digest in replay.SOURCE_FILES.items()):
        raise ValueError("The official policy or action normalization differs from the pinned release")
    replay.verify_checkpoint(args.original, replay.SOURCE_SHA)
    replay.verify_checkpoint(args.parent, V2_SHA)
    original = read_head(args.original)
    parent = read_head(args.parent)
    changed = tuple(np.flatnonzero(np.any(original != parent, axis=1)))
    if changed != ROWS:
        raise ValueError(f"Expected a two-row parent edit, found {changed}")
    processor = source.parent / "Qwen2.5-VL-3B-Instruct"
    if not (processor / "config.json").is_file():
        raise ValueError("The pinned local image processor is missing")
    os.environ.update(QWEN25_PATH=str(processor), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    sys.path.insert(0, str(source))
    os.chdir(source)
    from deploy.lingbot_robotwin_policy_rep import QwenPiServer

    device = torch.cuda.current_device()
    server = QwenPiServer(str(args.original), use_length=replay.ACTION_STEPS, chunk_ret=True)
    layer = server.vla.model.action_out_proj
    if not torch.equal(layer.weight, torch.as_tensor(original, device=device, dtype=torch.bfloat16)):
        raise ValueError("Loaded action head differs from the original BF16 checkpoint")
    tensors = {"original": original, "astra_v2": parent}
    if args.heads:
        with np.load(args.heads, allow_pickle=False) as matrix:
            tensors.update({"repair": matrix["repair"], "uniform": matrix["uniform"]})

    def set_head(variant):
        with torch.no_grad():
            layer.weight.copy_(torch.as_tensor(tensors[variant], device=device, dtype=layer.weight.dtype))

    def infer(record, observation):
        return replay.replay_once(server, record, observation, (), torch, np, device, False)[0]

    rows, features, measurements = [], [], []
    owners_checked = set()
    args.output.mkdir(parents=True, exist_ok=True)
    current = "original"
    for row, record, observation in read_frames(args.manifest):
        owner = row["owner"]
        if current != owner:
            set_head(owner)
            current = owner
        saved = observation[1]
        if args.heads:
            variants = {}
            for name in ("original", "astra_v2", "repair", "uniform"):
                set_head(name)
                current = name
                variants[name] = infer(record, observation)
            actual = variants[owner]
            upto = row["valid_tokens"]
            scale = np.maximum(np.abs(saved[:upto]).max(axis=0), 0.25)
            def distance(candidate):
                custom = (variants[candidate][:upto] - saved[:upto]) / scale
                return float(np.sqrt(np.mean(np.square(custom))))
            measurements.append({**row, "original_to_owner": distance("original"), "parent_to_owner": distance("astra_v2"),
                                 "repair_to_owner": distance("repair"), "uniform_to_owner": distance("uniform")})
        else:
            calls = []
            def capture(_module, inputs):
                if tuple(inputs[0].shape) != (1, 50, 768):
                    raise ValueError("Unexpected action head input shape")
                calls.append(replay.tensor_array(inputs[0])[0].copy())
            check_bare = infer(record, observation) if owner not in owners_checked else None
            handle = layer.register_forward_pre_hook(capture)
            try:
                actual = infer(record, observation)
            finally:
                handle.remove()
            if len(calls) != replay.DENOISE_STEPS or (check_bare is not None and check_bare.tobytes() != actual.tobytes()):
                raise ValueError("Hook affected the policy or missed a denoising step")
            owners_checked.add(owner)
            features.append(np.stack(calls))
        if actual.tobytes() != saved.tobytes():
            raise ValueError(f"Recorded actions differ from the fixed-input owner replay for {row['task']}:{row['chunk']}")
        rows.append(row)
        print(row["task"], row["chunk"], "fit" if row["fit"] else "reserved", "exact_owner_replay", flush=True)

    if args.heads:
        result = {"measure": "RMS executed-step action deviation from the owner, per-dimension scaled",
                  "all_owner_replays_exact": True, "frames": measurements}
        (args.output / "action_replay.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    else:
        np.savez(args.output / "projection_features.npz", activations=np.stack(features), original=original, parent=parent)
        (args.output / "projection_frames.json").write_text(json.dumps({"frames": rows}, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("original", "parent", "lingbot-root", "manifest", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--heads", type=Path, help="Evaluate precomputed repaired and uniform heads")
    args = parser.parse_args()
    for name, path in vars(args).items():
        if path is not None:
            setattr(args, name, path.resolve())
    run(args)
