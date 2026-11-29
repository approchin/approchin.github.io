#!/usr/bin/env python3
"""Read expert activations from verified original Randomized development inputs."""

import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from audit_capture import audit, audit_development, replay
from capture_bottle_phase_replays import BOTTLE_TASKS
from summarize import write_report


def anchor(text):
    task, seed, chunk = text.split(":")
    return task, int(seed), int(chunk)


def original_policy(source, checkpoint, torch):
    source, checkpoint = source.resolve(), checkpoint.resolve()
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if revision != replay.LINGBOT_REVISION or any(replay.hash_file(source / name) != digest
                                                 for name, digest in replay.SOURCE_FILES.items()):
        raise ValueError("The deployed model source differs from the pinned release")
    replay.verify_checkpoint(checkpoint, replay.SOURCE_SHA)
    processor = (source.parent / "Qwen2.5-VL-3B-Instruct").resolve(strict=True)
    os.environ.update(QWEN25_PATH=str(processor), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    sys.path.insert(0, str(source))
    os.chdir(source)
    from deploy.lingbot_robotwin_policy_rep import QwenPiServer

    class DiagnosticServer(QwenPiServer):
        def load_vla(self, *params, **keywords):
            # Convert the same weights before copying them to the shared GPU.
            return super().load_vla(*params, **keywords).to(dtype=torch.bfloat16)

    device = torch.cuda.current_device()
    server = DiagnosticServer(str(checkpoint), use_length=replay.ACTION_STEPS, chunk_ret=True)
    return server, device, revision


def recording_details(record, observation, action):
    task = record.episode["task"]
    if task not in BOTTLE_TASKS:
        return replay.record_details(record, observation, action, np)
    request, saved, seed = observation
    assets = record.episode["scene_parameters"]
    return {
        "scene_seed": record.key[0], "chunk_index": record.key[1], "timestep": record.query["timestep"],
        "official_success": record.episode["official_success"], "episode_steps": record.episode["timesteps"],
        "asset_pair": [assets["{A}"], assets["{B}"]],
        "gripper_inputs": [float(request["observation.state"][i]) for i in (6, 13)],
        "noise_seed": seed, "initial_flow_noise_sha256": record.query["noise"]["sha256"],
        "input_sha256": record.query["input_sha256"], "snapshot_sha256": replay.hash_file(record.path),
        "saved_actions_exact": action.tobytes() == saved.tobytes(),
    }


def token_window(start, count):
    """Half-open, zero-based action-token indices within a single returned chunk."""
    start = 0 if start is None else start
    if (type(start) is not int or type(count) is not int or start < 0 or count < 1
            or start + count > replay.ACTION_STEPS):
        raise ValueError(f"Action-token start plus positive count must fit within {replay.ACTION_STEPS} actions")
    return start, start + count


def action_slice(value, width, state_prefix, window, label):
    if state_prefix not in (0, 1) or tuple(value.shape) != (1, replay.ACTION_STEPS + state_prefix, width):
        raise ValueError(f"Unexpected {label} shape {value.shape} for {state_prefix} state tokens")
    start, stop = window
    return value[0, state_prefix + start:state_prefix + stop]


def probe(args):
    requested_start = getattr(args, "token_start", None)
    start, stop = token_window(requested_start, args.tokens)
    import torch

    tasks = list(dict.fromkeys(task for task, _, _ in args.anchor))
    if args.original is not None:
        evidence, verified = audit(args.original.resolve(), args.capture.resolve(), tasks)
    elif getattr(args, "guarded_development_inputs", None) is not None:
        from capture_original_query_prefix import read_guarded_development_inputs

        evidence, verified = read_guarded_development_inputs(args.guarded_development_inputs.resolve())
    elif getattr(args, "same_device_original", None) is not None:
        from collect_alarmclock_paired_original import replay_inputs

        evidence, verified = replay_inputs(args.same_device_original.resolve(), args.capture.resolve())
    else:
        evidence, verified = audit_development(args.capture.resolve(), tasks, args.development_run_seed)
    if args.append_development is not None:
        supplementary, additional = audit_development(
            args.append_development.resolve(), tasks, args.append_development_run_seed)
        if verified.keys() & additional.keys():
            raise ValueError("Original and independent Development query identities overlap")
        verified.update(additional)
        evidence = {"purpose": "observed and independent Development capture",
                    "observed": evidence, "development": supplementary}
    if len(set(args.anchor)) != len(args.anchor) or set(args.anchor) - verified.keys():
        raise ValueError("Every anchor must be a distinct verified original policy query")
    output = args.output.resolve()
    if args.reserve_lane:
        from probe_bottle_vision import reserve_development_probe
        reserve_development_probe(args, "bottle_action_expert_probe.pid")
    server, device, revision = original_policy(args.lingbot_root, args.checkpoint, torch)
    if getattr(args, "guarded_development_inputs", None) is not None:
        gpu = str(torch.cuda.get_device_properties(device).uuid)
        if gpu != evidence["gpu_uuid"]:
            raise ValueError("Guarded activation replay requires the accelerator used for its original rollouts")
    output.mkdir(parents=True)
    write_report(evidence, output / "input_audit.json")
    model = server.vla.model
    expert_model = model.qwenvl_with_expert.qwen_expert.model
    expert = expert_model.layers
    raw_key_prefix = "window_" if start else ""
    logical_keys = ["readout_input"] + (["final_norm_input"] if args.final_norm_input else [])
    for layer in args.raw_layers:
        suffix = "" if layer == 35 else f"_l{layer}"
        logical_keys.extend(("gate_input" + suffix, "down_input" + suffix))
    raw_keys = {name: raw_key_prefix + name for name in logical_keys}
    rows = []
    for task, seed, chunk in args.anchor:
        record = verified[task, seed, chunk]
        observation = replay.load_observation(record, np)
        signals = {"readout_input": []}
        norm_prefix = []
        noise_bytes = []

        def read_signal(label, width, state_prefix):
            def read(_module, inputs):
                selected = action_slice(inputs[0], width, state_prefix, (start, stop), label)
                array = replay.tensor_array(selected).copy()
                if not np.isfinite(array).all():
                    raise ValueError(f"Nonfinite {label} in {task}/{seed}/{chunk}")
                signals[label].append(array)
            return read

        handles = [model.action_out_proj.register_forward_pre_hook(read_signal("readout_input", 768, 0))]
        if requested_start is not None:
            def read_noise(_module, inputs):
                if noise_bytes:
                    return
                value = inputs[0].detach().contiguous()
                expected = record.query["noise"]
                if (tuple(value.shape) != (1, replay.ACTION_STEPS, 75) or list(value.shape) != expected["shape"]
                        or str(value.dtype) != "torch.bfloat16" or str(value.dtype) != expected["dtype"]):
                    raise ValueError("Unexpected native initial flow-noise layout")
                # The native sampler updates noise in place; detach the bytes before its first Euler step.
                raw = value.view(torch.uint8).cpu().numpy().reshape(-1).copy()
                if hashlib.sha256(raw.tobytes()).hexdigest() != expected["sha256"]:
                    raise ValueError(f"Initial flow-noise bytes differ in {task}/{seed}/{chunk}")
                noise_bytes.append(raw)

            handles.append(model.action_in_proj.register_forward_pre_hook(read_noise))
        if args.final_norm_input:
            signals["final_norm_input"] = []

            def read_norm(module, inputs):
                state_prefix = inputs[0].shape[1] - replay.ACTION_STEPS
                if state_prefix not in (0, 1):
                    raise ValueError(f"Unexpected action-expert final normalization input in {task}/{seed}/{chunk}")
                norm_prefix.append(state_prefix)
                read_signal("final_norm_input", 768, state_prefix)(module, inputs)

            handles.append(expert_model.norm.register_forward_pre_hook(read_norm))
        for layer in args.raw_layers:
            mlp = expert[layer].mlp
            suffix = "" if layer == 35 else f"_l{layer}"
            gate_key, down_key = "gate_input" + suffix, "down_input" + suffix
            signals[gate_key], signals[down_key] = [], []
            handles.append(mlp.gate_proj.register_forward_pre_hook(read_signal(gate_key, 768, 1)))
            handles.append(mlp.down_proj.register_forward_pre_hook(read_signal(down_key, 2752, 1)))
        try:
            action, features = replay.replay_once(server, record, observation, args.layers, torch, np, device, True)
        finally:
            for handle in handles:
                handle.remove()
        if action.tobytes() != observation[1].tobytes():
            raise ValueError(f"Hooked original commands differ from the archived policy reply in {task}/{seed}/{chunk}")
        if (any(len(values) != replay.DENOISE_STEPS for values in signals.values())
                or (requested_start is not None and len(noise_bytes) != 1)):
            raise ValueError(f"Incomplete denoising hook trace in {task}/{seed}/{chunk}")
        artifact = output / f"{task}_{seed}_q{chunk}.npz"
        arrays = {raw_keys[label]: np.stack(values) for label, values in signals.items()}
        if requested_start is not None:
            arrays["raw_action_token_indices"] = np.arange(start, stop, dtype=np.int32)
            arrays["initial_flow_noise_bytes"] = noise_bytes[0]
        with artifact.open("xb") as stream:
            np.savez_compressed(stream, action=action, **features, **arrays)
        first_action = record.query["timestep"]
        issued = min(replay.ACTION_STEPS, record.episode["timesteps"] - first_action)
        rows.append({"task": task, **recording_details(record, observation, action),
                     "final_norm_state_prefix_by_call": norm_prefix if args.final_norm_input else None,
                     "raw_absolute_action_range_half_open": [first_action + start, first_action + stop],
                     "raw_originally_executed_token_count": max(0, min(stop, issued) - start),
                     "full_returned_action_f32_sha256": hashlib.sha256(action.tobytes()).hexdigest(),
                     "activation_artifact": artifact.name, "activation_sha256": replay.hash_file(artifact)})
        print(f"Verified original hooked policy response {task}/{seed}/{chunk}", flush=True)
    write_report({"schema": "lingbot-phase-activation-window-v2" if start else "lingbot-phase-activation-v1",
                  "original_sha256": replay.SOURCE_SHA, "probe_source_sha256": replay.hash_file(Path(__file__)),
                  "lingbot_git": revision, "device": torch.cuda.get_device_name(device),
                  "layers": args.layers, "raw_layers": args.raw_layers, "terminal_action_tokens": args.tokens if not start else 0,
                  "raw_action_token_start": start, "raw_action_token_stop_exclusive": stop,
                  "raw_action_token_count": args.tokens, "raw_signal_keys": raw_keys,
                  "raw_source_state_token_counts": {
                      name: (0 if name == "readout_input" else "per recording: final_norm_state_prefix_by_call"
                             if name == "final_norm_input" else 1) for name in logical_keys},
                  "raw_axis_order": ["Euler call", "action token within requested window", "feature"],
                  "initial_flow_noise_storage": ({"npz_key": "initial_flow_noise_bytes", "dtype": "torch.bfloat16",
                      "shape": [1, replay.ACTION_STEPS, 75], "stored_as": "flat uint8, native byte order",
                      "byteorder": sys.byteorder} if requested_start is not None else None),
                  "full_chunk_scope": {"action": "all 50 returned commands, 14 RoboTwin coordinates",
                      "normalized_velocity": "all 10 Euler calls and all 50 returned action tokens",
                      "summary_arrays": ["action_hidden", *(f"swiglu_{layer}" for layer in args.layers)],
                      "summary_action_windows_half_open": replay.ACTION_WINDOWS,
                      "summary_denoise_bands_half_open": replay.DENOISE_BANDS,
                      "summary_statistics": replay.STATS},
                  "scope": evidence["purpose"], "recordings": rows}, output / "probe_manifest.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--original", type=Path)
    mode.add_argument("--development-run-seed", type=int)
    mode.add_argument("--same-device-original", type=Path, help="Verified fresh original rollouts for the six alarm-clock scenes")
    mode.add_argument("--guarded-development-inputs", type=Path, help="Original late-phase and protected observations on one GPU")
    parser.add_argument("--append-development", type=Path, help="Also open a separate original Development capture")
    parser.add_argument("--append-development-run-seed", type=int)
    for name in ("capture", "lingbot-root", "checkpoint", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--anchor", action="append", type=anchor, required=True, help="TASK:EFFECTIVE_SEED:CHUNK")
    parser.add_argument("--layers", nargs="+", type=int, default=(8, 17, 26, 35))
    parser.add_argument("--raw-layers", nargs="+", type=int, default=(35,))
    parser.add_argument("--tokens", type=int, default=20, help="Number of contiguous raw action tokens to capture")
    parser.add_argument("--token-start", type=int, help="Zero-based first raw action token (default 0); an explicit start also saves the exact original initial noise bytes")
    parser.add_argument("--readout-only", action="store_true", help="Save the action readout without intermediate expert features")
    parser.add_argument("--final-norm-input", action="store_true", help="Also record original residuals before the action-expert final norm")
    parser.add_argument("--reserve-lane", action="store_true", help="Use the verified shared-runtime Development slot")
    args = parser.parse_args()
    if args.readout_only:
        args.layers, args.raw_layers, args.final_norm_input = (), (), False
    if ((args.append_development is None) != (args.append_development_run_seed is None)
            or (args.append_development is not None and args.original is None)):
        parser.error("Provide both append-Development options together with an observed original capture")
    try:
        token_window(args.token_start, args.tokens)
    except ValueError as error:
        parser.error(str(error))
    if (args.output.exists()
            or any(len(indices) != len(set(indices)) or any(not 0 <= layer < 36 for layer in indices)
                   for indices in (args.layers, args.raw_layers))):
        parser.error("Choose valid expert layers, a valid token count and a new output directory")
    probe(args)
