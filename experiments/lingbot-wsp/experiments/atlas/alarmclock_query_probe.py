#!/usr/bin/env python3
"""Test temporal selectivity of the measured late-prefix key path offline."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from alarmclock_observation_probe import TASK, assemble
from alarmclock_prefix_probe import PAIRS, run_branch, validate_cache
from alarmclock_readout_ablation import tcp_points
from audit_capture import audit_development, replay
from measure_alarmclock import arms_from_urdf
from probe_phase import original_policy
from summarize import read_object, require, write_report


LAYERS = tuple(range(30, 36))
ACTION_OFFSET = 1
PROTECT_QUERY_ONE = (3300013, 3300024, 3300029, 3300033, 3300035, 3300027)
PROTECT_QUERY_ZERO = (3300014, 3300037, 3300018, 3300006)


def selective_replay(server, record, inputs, torch, device, donor, rows):
    """Use donor keys only in the specified action-query rows of this replay."""
    model = server.vla.model
    backbone = model.qwenvl_with_expert
    predict, attention = model.predict_velocity, backbone.attention_interface
    euler_steps = 0
    active_calls = []
    validate_cache(donor["cache"])

    def predict_once(state, pad, cache, actions, expert_images, time):
        nonlocal euler_steps
        euler_steps += 1
        require(torch.equal(pad, donor["pad_masks"]), "A donor uses a different prefix mask")
        validate_cache(cache)
        layer = -1

        def apply(query, key, value, mask):
            nonlocal layer
            layer += 1
            if layer not in LAYERS:
                return attention(query, key, value, mask)
            active_calls.append(layer)
            native, changed = cache[layer]["key_states"], donor["cache"][layer]["key_states"]
            count = native.shape[1]
            require(query.shape[1] == ACTION_OFFSET + replay.ACTION_STEPS
                    and key.shape[1] == count + query.shape[1]
                    and native.shape == changed.shape and native.dtype == changed.dtype
                    and torch.equal(native, key[:, :count]), "Original prefix and action-query positions did not verify")
            changed_key = torch.cat((changed, key[:, count:]), dim=1)
            treated = attention(query, changed_key, value, mask)
            if rows is None:
                return treated
            base = attention(query, key, value, mask)
            require(base.shape == treated.shape and base.shape[:2] == query.shape[:2], "Unexpected attention output shape")
            mixed = base.clone()
            mixed[:, rows] = treated[:, rows]
            return mixed

        with patch.object(backbone, "attention_interface", apply):
            result = predict(state, pad, cache, actions, expert_images, time)
        require(layer == 35, "Expected 36 suffix attention calls per Euler step")
        return result

    with patch.object(model, "predict_velocity", predict_once):
        commands, _ = replay.replay_once(server, record, inputs, (), torch, np, device, False)
    require(euler_steps == replay.DENOISE_STEPS and active_calls == list(LAYERS) * euler_steps,
            "Selected attention layers were not visited on every Euler step")
    return commands


def trace_original_q(server, record, inputs, torch, device):
    expert = server.vla.model.qwenvl_with_expert.qwen_expert.model.layers
    traces = {layer: [] for layer in LAYERS}

    def mark(layer):
        def before(_module, args):
            x = args[0]
            require(tuple(x.shape) == (1, 51, 768), "Unexpected input to the official action-expert query projection")
            traces[layer].append(replay.tensor_array(x[0, :ACTION_OFFSET + 10]).copy())
        return before

    handles = [expert[layer].self_attn.q_proj.register_forward_pre_hook(mark(layer)) for layer in LAYERS]
    try:
        commands, _ = replay.replay_once(server, record, inputs, (), torch, np, device, False)
    finally:
        for handle in handles:
            handle.remove()
    require(all(len(rows) == replay.DENOISE_STEPS for rows in traces.values()), "Incomplete native Q-input trace")
    return commands, {f"layer_{layer}": np.stack(rows) for layer, rows in traces.items()}


def command_delta(arms, arm, prefix, native, other):
    pose_change = (tcp_points(other, arms) - tcp_points(native, arms))[:, :prefix] * 1000
    active = tuple(arms).index(arm)
    late = 5 if prefix == 9 else 4
    return {"first_signed_active_z_mm": float(pose_change[active, 0, 2]),
            "late_mean_signed_active_z_mm": float(pose_change[active, late:, 2].mean()),
            "both_arms_first_command_max_tcp_delta_mm": float(np.linalg.norm(pose_change[:, 0], axis=-1).max()),
            "inactive_arm_max_tcp_delta_mm": float(np.linalg.norm(pose_change[1 - active], axis=-1).max()),
            "active_gripper_max_command_delta": float(np.abs(other[:prefix, 6 + 7 * active] - native[:prefix, 6 + 7 * active]).max()),
            "active_z_change_by_command_mm": pose_change[active, :, 2].tolist()}


def save_trace(out, record, noise_record, trace, group, executed):
    filename = f"q_input_{record.key[0]}_{record.key[1]}_noise_{noise_record.key[0]}.npz"
    target = out / filename
    with target.open("xb") as stream:
        np.savez_compressed(stream, **trace)
    return {"scene_seed": record.key[0], "query": record.key[1], "noise_scene_seed": noise_record.key[0],
            "official_original_success": record.episode["official_success"], "arm": record.arm, "asset": record.asset,
            "native_noise": record.key == noise_record.key, "kind": group, "shared_executed_commands": executed,
            "captured_suffix_positions": {"state": 0, "actions": [1, 10]}, "archive": filename,
            "sha256": replay.hash_file(target)}


def run(args):
    import torch

    out, inverse = args.output.resolve(), args.inverse.resolve()
    require(not out.exists(), "Choose a new query probe output directory")
    approved = read_object(inverse / "prefix_probe_result.json")
    require(approved["mode"] == "repair_keys" and approved["original_sha256"] == replay.SOURCE_SHA,
            "The measured original inverse-key evidence is required")
    pairs = {(x["rise_seed"], x["comparator_seed"], x["noise_source"]): x for x in approved["draws"]}
    require(set(pairs) == {(r, c, n) for r, c in PAIRS for n in (0, 1)}, "Missing or extra measured noisy pairing")
    _, verified = audit_development(args.capture.resolve(), [TASK], 32)
    arms = arms_from_urdf(args.urdf)
    for row in pairs.values():
        require(row["same_source_byte_exact"] and row["full_cache_matches_direct_image_change_byte_exact"]
                and replay.hash_file(inverse / row["raw_command_archive"]) == row["raw_command_sha256"],
                "The inverse-key reference receipts did not verify")

    server, device, revision = original_policy(args.lingbot_root, args.checkpoint, torch)
    out.mkdir(parents=True)
    evidence, traces = [], []
    for rise, comparator in PAIRS:
        records = [verified[(TASK, seed, 1)] for seed in (comparator, rise)]
        observations = [replay.load_observation(r, np) for r in records]
        for noise, noise_record in enumerate(records):
            expected = pairs[rise, comparator, noise]
            count = expected["shared_executed_commands"]
            require(count in (6, 9), "Expected the recorded shared six- or nine-command prefix")
            late = (5, 6) if count == 6 else (6, 7, 8, 9)
            early = tuple(range(1, len(late) + 1))
            native_in = assemble(observations, (1, 1, 1, noise))
            donor_in = assemble(observations, (0, 1, 1, noise))
            native, own_cache = run_branch(server, noise_record, native_in, torch, device)
            direct, donor = run_branch(server, noise_record, donor_in, torch, device)
            traced, trace = trace_original_q(server, noise_record, native_in, torch, device)
            require(traced.tobytes() == native.tobytes(), "Native Q tracing changed actions")
            with np.load(inverse / expected["raw_command_archive"], allow_pickle=False) as archived:
                require(archived["native"].tobytes() == native.tobytes()
                        and archived["direct_image_change"].tobytes() == direct.tobytes(), "Archived controls changed")
                old_full = archived["keys_30_to_35"].tobytes()
            traces.append(save_trace(out, records[1], noise_record, trace, "rising_q1", count))
            sham = selective_replay(server, noise_record, native_in, torch, device, own_cache, late)
            full = selective_replay(server, noise_record, native_in, torch, device, donor, None)
            require(sham.tobytes() == native.tobytes() and full.tobytes() == old_full,
                    "Query-level shim failed the same-source or unrestricted cached-key control")
            high = selective_replay(server, noise_record, native_in, torch, device, donor, late)
            low = selective_replay(server, noise_record, native_in, torch, device, donor, early)
            branches = {"native": native, "sham": sham, "all_queries": full, "early_queries": low, "late_queries": high}
            artifact = out / f"timing_{rise}_{comparator}_{noise}.npz"
            with artifact.open("xb") as stream:
                np.savez_compressed(stream, **branches)
            effects = {k: command_delta(arms, records[1].arm, count, native, v) for k, v in branches.items()}
            evidence.append({"rise_seed": rise, "comparator_seed": comparator, "noise_source": noise,
                             "arm": records[1].arm, "common_executed_commands": count, "early_queries": early,
                             "late_queries": late, "same_source_exact": True, "unrestricted_archive_exact": True,
                             "effects": effects, "raw_archive": artifact.name, "raw_sha256": replay.hash_file(artifact)})
            print(f"Verified token-restricted replay {rise}/{comparator} draw {noise}", flush=True)

    for seeds, chunk, group in ((PROTECT_QUERY_ONE, 1, "protected_q1"), (PROTECT_QUERY_ZERO, 0, "approach_q0")):
        for seed in seeds:
            record = verified[(TASK, seed, chunk)]
            inputs = replay.load_observation(record, np)
            actions, trace = trace_original_q(server, record, inputs, torch, device)
            require(actions.tobytes() == inputs[1].tobytes(), "Protected original replay changed actions")
            executed = min(10, record.episode["timesteps"] - record.query["timestep"])
            traces.append(save_trace(out, record, record, trace, group, executed))

    write_report({"schema": "wsp-alarmclock-action-query-timing-v1", "purpose": "offline fixed-input timing diagnostic",
                  "original_sha256": replay.SOURCE_SHA, "lingbot_revision": revision, "layer_indices": LAYERS,
                  "draws": evidence, "q_inputs": traces}, out / "query_probe_result.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "inverse", "urdf", "lingbot-root", "checkpoint", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    run(parser.parse_args())
