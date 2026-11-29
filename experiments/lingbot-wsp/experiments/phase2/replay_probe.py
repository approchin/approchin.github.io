#!/usr/bin/env python3
"""Replay saved development observations through the pinned LingBot-VLA v1 policy.

Select individual observations with repeated --pick SCENE:CHUNK. The default
uses a success and up to two matched failures. The compact JSON is for review.
The NPZ contains per-channel aggregate features and fixed-input action readouts.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from paired_eval import CAMERAS, CONFIG_HASHES, PAIR_PROTOCOL, SOURCE_SHA, hash_file


LINGBOT_REVISION = "fbf10a91df806cb8a5807f8fe1052dc7c6d1d3ef"
POLICY_FILE = "deploy/lingbot_robotwin_policy_rep.py"
NORM_FILE = "assets/norm_stats/robotwin_all_new.json"
SOURCE_FILES = {
    POLICY_FILE: "1bb4305b3ac6739134bb9bc3ac7d4fae50e348ab8dffa54955ab7a9810c7f93f",
    NORM_FILE: "288596218d01c380c8c8333973898e27cf66eccf61c786965b9bccd8b39e856a",
    "lingbotvla/models/vla/pi0/modeling_lingbot_vla.py": "aa66bda913db93fb40369c2cb0e8dc34755388e9ac2288ab4d17db90ca8b42da",
}
ACTION_STEPS = 50
DENOISE_STEPS = 10
DENOISE_BANDS = ((0, 3), (3, 7), (7, 10))
ACTION_WINDOWS = ((0, 5), (5, 20), (20, 50))
STATS = ("mean", "mean_square", "positive_fraction")
MODEL_TO_ROBOT = (0, 1, 2, 3, 4, 5, 14, 6, 7, 8, 9, 10, 11, 15)
EXPERT_LAYERS = "model.qwenvl_with_expert.qwen_expert.model.layers"
DEFAULT_LAYERS = (32, 33, 34, 35)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


@dataclass(frozen=True)
class Recording:
    path: Path
    episode: dict
    query: dict

    @property
    def key(self):
        return self.episode["actual_seed"], self.query["chunk_index"]

    @property
    def arm(self):
        return self.episode["scene_parameters"]["{a}"]

    @property
    def asset(self):
        return self.episode["scene_parameters"]["{A}"]


def discover_recordings(root):
    protocol = load_json(root / "run.json")["protocol"]
    if (protocol.get("split"), protocol.get("run_seed"), protocol.get("lingbot_git")) not in {
        ("dev", 0, LINGBOT_REVISION), ("dev", 1, LINGBOT_REVISION),
    }:
        raise ValueError("Replay requires a Phase 2 development run from the pinned lingbot source")
    if (protocol.get("arm", {}).get("variant"), protocol.get("arm", {}).get("model_sha256"),
            protocol.get("arm", {}).get("pair_protocol")) != ("original", SOURCE_SHA, PAIR_PROTOCOL):
        raise ValueError("Replay observations must come from the original checkpoint and paired runner")
    if not protocol.get("save_dev_observations"):
        raise ValueError("This development run has no saved observations")
    recordings = {}
    for metadata in sorted((root / "click_bell" / "rollouts").glob("*/episode.json")):
        episode = load_json(metadata)
        if episode["task"] != "click_bell" or episode["setting"] != "demo_clean":
            raise ValueError(f"Unexpected episode protocol in {metadata}")
        with (metadata.parent / "trajectory.jsonl").open(encoding="utf-8") as trajectory:
            for line in trajectory:
                row = json.loads(line)
                if row["event"] == "paired_query" and "saved_observation" in row:
                    chunk = row["chunk_index"]
                    expected = f"observations/chunk_{chunk:03d}.npz"
                    if row["saved_observation"] != expected or row["timestep"] != chunk * ACTION_STEPS:
                        raise ValueError(f"Invalid saved observation path or timestep in {metadata}")
                    record = Recording(metadata.parent / expected, episode, row)
                    if record.key in recordings or not record.path.is_file():
                        raise ValueError(f"Duplicate or missing recording {record.key}")
                    recordings[record.key] = record
    if not recordings:
        raise ValueError("No accepted development episode has a saved observation")
    return recordings


def choose_recordings(recordings, picks):
    if picks:
        if len(set(picks)) != len(picks) or len(picks) > 12 or any(pick not in recordings for pick in picks):
            raise ValueError("Select 1–12 distinct saved development observations by SCENE:CHUNK")
        return [recordings[pick] for pick in picks]
    episodes = sorted((row for row in recordings.values() if row.key[1] == 0), key=lambda row: row.key)
    successes = [row for row in episodes if row.episode["official_success"]]
    failures = [row for row in episodes if not row.episode["official_success"]]
    first = min(
        successes,
        key=lambda row: (
            -min(2, sum(other.arm == row.arm and other.asset == row.asset for other in failures)),
            row.episode["timesteps"], row.key,
        ),
        default=None,
    )
    if first:
        failures.sort(key=lambda row: (first.arm != row.arm, first.asset != row.asset, row.key))
    selected = []
    for start in ([first] if first else []) + failures[:2]:
        scene = start.key[0]
        last = max(chunk for seed, chunk in recordings if seed == scene)
        chunks = {0, last}
        if not start.episode["official_success"] and (scene, 1) in recordings:
            chunks.add(1)
        selected.extend(recordings[scene, chunk] for chunk in sorted(chunks))
    return selected


def load_observation(record, np):
    with np.load(record.path, allow_pickle=False) as contents:
        request = {f"observation.images.{camera}": contents[camera] for camera in CAMERAS}
        for image in request.values():
            if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
                raise ValueError(f"Expected uint8 HWC RGB in {record.path}")
        state, action = contents["state"], contents["action"]
        if state.shape != (14,) or action.shape != (ACTION_STEPS, 14):
            raise ValueError(f"Unexpected state or action shape in {record.path}")
        if not np.isfinite(state).all() or not np.isfinite(action).all():
            raise ValueError(f"Non-finite state or action in {record.path}")
        request["observation.state"] = state
        for name, value in request.items():
            if hashlib.sha256(value.tobytes()).hexdigest() != record.query["input_sha256"][name]:
                raise ValueError(f"Input hash mismatch for {name} in {record.path}")
        prompt = contents["task"].item()
        seed = int(contents["noise_seed"].item())
        key = int(contents["actual_seed"].item()), int(contents["chunk_index"].item())
        if prompt != record.episode["instruction"] or key != record.key or seed != record.query["noise"]["seed"]:
            raise ValueError(f"Observation metadata mismatch in {record.path}")
        request["task"] = prompt
    return request, action.astype(np.float32), seed


def tensor_array(value):
    return value.detach().float().cpu().numpy()


def token_statistics(value, np):
    result = []
    for start, end in ACTION_WINDOWS:
        window = value[start:end]
        result.append(np.stack((window.mean(0), np.square(window).mean(0), (window > 0).mean(0, dtype=np.float32))))
    return np.stack(result)


def replay_once(server, record, observation, layer_indices, torch, np, device, capture_features):
    request, _, seed = observation
    initial_noise = {}
    streamed_features = {}
    streamed_velocities = []
    handles = []

    def read_noise(_module, inputs):
        if not initial_noise:
            initial = inputs[0].detach().contiguous()
            raw = initial.view(torch.uint8).cpu().numpy()
            initial_noise.update({
                "shape": list(initial.shape), "dtype": str(initial.dtype),
                "sha256": hashlib.sha256(raw.tobytes()).hexdigest(),
            })

    def read_action_output(_module, inputs, output):
        if tuple(inputs[0].shape) != (1, ACTION_STEPS, 768) or tuple(output.shape) != (1, ACTION_STEPS, 75):
            raise RuntimeError("Unexpected action readout tensor shape")
        streamed_features["action_hidden"].append(token_statistics(tensor_array(inputs[0])[0], np))
        streamed_velocities.append(tensor_array(output)[0][:, MODEL_TO_ROBOT])

    def read_swiglu(index):
        name = f"swiglu_{index}"

        def read(_module, inputs):
            if tuple(inputs[0].shape) != (1, ACTION_STEPS + 1, 2752):
                raise RuntimeError(f"Unexpected action expert layer {index} down_proj input shape")
            # First suffix token is the state. Remaining tokens are action timesteps.
            streamed_features[name].append(token_statistics(tensor_array(inputs[0])[0, 1:], np))

        return read

    model = server.vla.model
    server.infer({"reset": True, "robo_name": "aloha-agilex"})
    try:
        handles.append(model.action_in_proj.register_forward_pre_hook(read_noise))
        if capture_features:
            streamed_features = {name: [] for name in ["action_hidden", *(f"swiglu_{i}" for i in layer_indices)]}
            handles.append(model.action_out_proj.register_forward_hook(read_action_output))
            expert = model.qwenvl_with_expert.qwen_expert.model.layers
            for index in layer_indices:
                handles.append(expert[index].mlp.down_proj.register_forward_pre_hook(read_swiglu(index)))
        fresh = {name: value if isinstance(value, str) else value.copy() for name, value in request.items()}
        with torch.random.fork_rng(devices=[device]):
            torch.manual_seed(seed)
            output = server.infer(fresh)
    finally:
        for handle in handles:
            handle.remove()

    expected = {name: record.query["noise"][name] for name in ("shape", "dtype", "sha256")}
    if initial_noise != expected:
        raise RuntimeError(f"Initial flow noise differs for {record.key}: expected {expected}, got {initial_noise}")
    actions = np.asarray(output["action"], dtype=np.float32)
    if actions.shape != (ACTION_STEPS, 14) or not np.isfinite(actions).all():
        raise RuntimeError(f"Invalid replay action for {record.key}")
    features = {}
    if capture_features:
        for name, calls in streamed_features.items():
            if len(calls) != DENOISE_STEPS:
                raise RuntimeError(f"Expected {DENOISE_STEPS} calls to {name}, saw {len(calls)} for {record.key}")
            by_step = np.stack(calls)
            features[name] = np.stack([by_step[first:last].mean(0) for first, last in DENOISE_BANDS])
        features["normalized_velocity"] = np.stack(streamed_velocities)
        if not all(np.isfinite(array).all() for array in features.values()):
            raise RuntimeError(f"Non-finite activations in {record.key}")
    return actions, features


def record_details(record, observation, actual, np):
    request, saved, seed = observation
    t = record.query["timestep"]
    end = record.episode["timesteps"]
    success = record.episode["official_success"]
    grip = float(request["observation.state"][6 if record.arm == "left" else 13])
    phase = "entry" if t == 0 else "intermediate"
    if success and t <= end - 1 < t + ACTION_STEPS:
        phase = "success_precursor" if t else "entry"
    elif not success and t >= 150 and grip < 0.2:
        phase = "late_failed_closed"
    return {
        "scene_seed": record.key[0], "chunk_index": record.key[1], "timestep": t,
        "official_success": success, "episode_steps": end, "arm": record.arm, "asset": record.asset,
        "phase": phase, "gripper_at_query": grip, "geometry_at_query": record.query.get("bell_geometry"),
        "noise_seed": seed, "initial_flow_noise_sha256": record.query["noise"]["sha256"],
        "input_sha256": record.query["input_sha256"], "snapshot_sha256": hash_file(record.path),
        "saved_actions_exact": actual.tobytes() == saved.tobytes(),
        "saved_actions_max_abs_delta": float(np.max(np.abs(actual - saved))),
    }


def contrast(rows, arrays, first, second, name, top, np):
    ranked = {}
    for key, features in arrays.items():
        if key != "action_hidden" and not key.startswith("swiglu_"):
            continue
        # Use all denoise bands, weighted by their number of steps, for action tokens 0:5.
        weights = [end - start for start, end in DENOISE_BANDS]
        means = np.average(features[:, :, 0, 0], axis=1, weights=weights)
        seconds = np.average(features[:, :, 0, 1], axis=1, weights=weights)
        a, b = means[first].mean(0), means[second].mean(0)
        pooled_rms = np.sqrt((seconds[first].mean(0) + seconds[second].mean(0)) / 2)
        active = pooled_rms > 0
        if not active.any():
            ranked[key] = []
            continue
        floor = max(1e-8, float(np.median(pooled_rms[active])) * 0.1)
        score = np.abs(b - a) / (pooled_rms + floor)
        indices = np.argsort(-score, kind="stable")
        indices = indices[score[indices] > 0][:top]
        ranked[key] = [{
            "index": int(j), "score": round(float(score[j]), 5),
            "first_mean": round(float(a[j]), 6), "second_mean": round(float(b[j]), 6),
            "first_values": [round(float(x), 6) for x in means[first, j]],
            "second_values": [round(float(x), 6) for x in means[second, j]],
            "pooled_rms": round(float(pooled_rms[j]), 6),
        } for j in indices]
    return {
        "contrast": name, "first": [[rows[i]["scene_seed"], rows[i]["chunk_index"]] for i in first],
        "second": [[rows[i]["scene_seed"], rows[i]["chunk_index"]] for i in second],
        "action_token_window": [0, 5], "top_channels": ranked,
    }


def rank_contrasts(rows, arrays, top, np):
    entries = {row["scene_seed"]: i for i, row in enumerate(rows) if row["phase"] == "entry"}
    stalls = {}
    for i, row in sorted(enumerate(rows), key=lambda item: item[1]["timestep"]):
        if row["phase"] == "late_failed_closed":
            stalls[row["scene_seed"]] = i
    shared = sorted(entries.keys() & stalls.keys())
    results = []
    if shared:
        results.append(contrast(rows, arrays, [entries[s] for s in shared], [stalls[s] for s in shared],
                                "same_scene_entry_to_late_closed_failure", top, np))
    precursors = [i for i, row in enumerate(rows) if row["phase"] == "success_precursor"]
    for arm, asset in sorted({(rows[i]["arm"], rows[i]["asset"]) for i in precursors}):
        success = [i for i in precursors if (rows[i]["arm"], rows[i]["asset"]) == (arm, asset)]
        failure = [i for i in stalls.values() if (rows[i]["arm"], rows[i]["asset"]) == (arm, asset)]
        if failure:
            results.append(contrast(rows, arrays, success, failure, f"success_precursor_to_late_failure_{arm}_{asset}", top, np))
        success_chunks = {rows[i]["chunk_index"] for i in success}
        for chunk in sorted(success_chunks):
            success_here = [i for i in success if rows[i]["chunk_index"] == chunk]
            failure_here = [i for i, r in enumerate(rows) if (
                not r["official_success"] and (r["arm"], r["asset"], r["chunk_index"]) == (arm, asset, chunk)
            )]
            if failure_here:
                results.append(contrast(rows, arrays, success_here, failure_here,
                                        f"same_chunk_{chunk}_success_to_failure_{arm}_{asset}", top, np))
    return results


def verify_checkpoint(directory, expected_sha):
    weights = directory / "model.safetensors"
    if set(directory.glob("*.safetensors")) != {weights}:
        raise ValueError(f"Expected one complete model.safetensors in {directory}")
    for name, expected in {"model.safetensors": expected_sha, **CONFIG_HASHES}.items():
        if hash_file(directory / name) != expected:
            raise ValueError(f"Checkpoint hash differs for {directory / name}")


def pick_type(value):
    try:
        scene, chunk = value.split(":")
        return int(scene), int(chunk)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Use SCENE:CHUNK") from exc


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("lingbot-root", "checkpoint-dir", "dev-run", "output-dir"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--pick", action="append", type=pick_type)
    parser.add_argument("--layers", nargs="+", type=int, default=DEFAULT_LAYERS, help="Zero-based expert layers")
    parser.add_argument("--top", type=int, default=5, help="Channels per layer and reported contrast")
    parser.add_argument("--candidate-dir", type=Path, help="Optional edited checkpoint from weight_edit.py")
    args = parser.parse_args()
    if not 1 <= args.top <= 20 or len(args.layers) > 4 or len(set(args.layers)) != len(args.layers) or not all(
        0 <= i < 36 for i in args.layers
    ):
        parser.error("Select one to four distinct layers in 0–35 and 1–20 reported channels per layer")
    return args


def main():
    args = parse_args()
    import numpy as np

    source, checkpoint, dev_run, output = (
        path.resolve() for path in (args.lingbot_root, args.checkpoint_dir, args.dev_run, args.output_dir)
    )
    candidate = args.candidate_dir.resolve() if args.candidate_dir else None
    if output.exists():
        raise ValueError(f"Probe output already exists: {output}")
    processor = Path(os.environ.get("QWEN25_PATH", source.parent / "Qwen2.5-VL-3B-Instruct")).resolve(strict=True)
    if not (processor / "config.json").is_file():
        raise ValueError(f"Missing local Qwen2.5-VL processor configuration in {processor}")
    os.environ.update(QWEN25_PATH=str(processor), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    recordings = choose_recordings(discover_recordings(dev_run), args.pick)
    observations = [load_observation(row, np) for row in recordings]
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if revision != LINGBOT_REVISION or any(hash_file(source / name) != digest for name, digest in SOURCE_FILES.items()):
        raise ValueError("The source or deployment files differ from the pinned Phase 1 checkout")
    verify_checkpoint(checkpoint, SOURCE_SHA)
    candidate_sha = None
    if candidate:
        receipt = load_json(candidate / "weight_edit_receipt.json")
        candidate_sha = receipt["output"]["files"]["model.safetensors"]["sha256"]
        if receipt["rollback"]["model_sha256"] != SOURCE_SHA or candidate_sha == SOURCE_SHA:
            raise ValueError("Candidate receipt must describe a distinct edit to the official original")
        verify_checkpoint(candidate, candidate_sha)

    sys.path.insert(0, str(source))
    os.chdir(source)
    import torch
    from deploy.lingbot_robotwin_policy_rep import QwenPiServer

    device = torch.cuda.current_device()
    server = QwenPiServer(str(checkpoint), use_length=ACTION_STEPS, chunk_ret=True)
    print(f"Probing {len(recordings)} saved observations on {torch.cuda.get_device_name(device)}", flush=True)
    bare, _ = replay_once(server, recordings[0], observations[0], (), torch, np, device, False)
    rows, features, original_actions = [], {}, []
    for index, (record, observation) in enumerate(zip(recordings, observations)):
        actual, captured = replay_once(server, record, observation, args.layers, torch, np, device, True)
        if index == 0 and bare.tobytes() != actual.tobytes():
            raise RuntimeError("First hooked action differs from same-input, same-noise bare policy")
        rows.append(record_details(record, observation, actual, np))
        original_actions.append(actual)
        for name, matrix in captured.items():
            features.setdefault(name, []).append(matrix)
        print(f"  scene {record.key[0]}, chunk {record.key[1]}, exact logged actions {rows[-1]['saved_actions_exact']}", flush=True)
    arrays = {name: np.stack(items) for name, items in features.items()}
    arrays["original_action"] = np.stack(original_actions)
    arrays["saved_action"] = np.stack([observation[1] for observation in observations])
    arrays["observed_state"] = np.stack([observation[0]["observation.state"] for observation in observations])
    del server
    gc.collect()
    torch.cuda.empty_cache()

    if candidate:
        server = QwenPiServer(str(candidate), use_length=ACTION_STEPS, chunk_ret=True)
        arrays["candidate_action"] = np.stack([
            replay_once(server, record, observation, (), torch, np, device, False)[0]
            for record, observation in zip(recordings, observations)
        ])
        delta = arrays["candidate_action"] - arrays["original_action"]
        arrays["candidate_minus_original"] = delta
        for row, changes in zip(rows, delta):
            row["candidate_action_delta"] = {
                "max_abs": float(np.abs(changes).max()),
                "mean_abs": float(np.abs(changes).mean()),
                "mean_first5_by_raw_dimension": [round(float(x), 7) for x in changes[:5].mean(0)],
            }

    summary = {
        "protocol": "wsp-dev-fixed-noise-probe-v1", "lingbot_revision": revision,
        "original_sha256": SOURCE_SHA, "candidate_sha256": candidate_sha,
        "gpu": torch.cuda.get_device_name(device), "torch": str(torch.__version__), "cuda": torch.version.cuda,
        "all_original_actions_exact": all(row["saved_actions_exact"] for row in rows),
        "first_case_hook_output_exact": True, "observations": rows,
        "arrays": {name: list(value.shape) for name, value in arrays.items()},
        "feature_axes": ["observation", "denoise_band", "action_token_window", "statistic", "channel"],
        "feature_sources": {
            "action_hidden": "model.action_out_proj input, normalized final action tokens",
            **{f"swiglu_{i}": f"{EXPERT_LAYERS}.{i}.mlp.down_proj input after SwiGLU, action tokens only" for i in args.layers},
        },
        "feature_stats": STATS, "denoise_call_bands": DENOISE_BANDS, "action_token_windows": ACTION_WINDOWS,
        "velocity_axis_order": ["observation", "denoise_call", "action_token", "raw_robot_column"],
        "velocity_internal_indices_in_robot_order": MODEL_TO_ROBOT,
        "contrast_score": "Absolute difference of group signed means divided by pooled RMS plus 0.1 times the median nonzero pooled RMS. Descriptive only.",
        "contrasts": rank_contrasts(rows, arrays, args.top, np),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".wsp-probe-", dir=output.parent) as work:
        stage = Path(work) / "probe"
        stage.mkdir()
        np.savez_compressed(stage / "activations.npz", **arrays)
        (stage / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        stage.rename(output)


if __name__ == "__main__":
    main()
