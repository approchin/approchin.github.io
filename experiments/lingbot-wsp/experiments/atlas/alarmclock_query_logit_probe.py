#!/usr/bin/env python3
"""Measure the best per-row Q-only logit fit to a real donor-key change."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from alarmclock_observation_probe import TASK, assemble
from alarmclock_prefix_probe import run_branch, validate_cache
from alarmclock_query_probe import LAYERS
from audit_capture import audit_development, replay
from probe_phase import original_policy
from summarize import read_object, require, write_report


CASES = ((3300014, 3300013), (3300037, 3300024))
STEPS = (0, 4, 9)


def bounds(design, target, queries):
    """Center over all valid keys, then solve with an unrestricted rotated Q."""
    a = design - design.mean(axis=0, keepdims=True)
    b = target - target.mean(axis=0, keepdims=True)
    u, s, vh = np.linalg.svd(a, full_matrices=False)
    rank = int((s > s[0] * np.finfo(np.float64).eps * max(a.shape)).sum())
    projected = u[:, :rank].T @ b
    residual = b - u[:, :rank] @ projected
    correction = vh[:rank].T @ (projected / s[:rank, None])
    teacher_norm = np.linalg.norm(b, axis=0)
    error_norm = np.linalg.norm(residual, axis=0)
    change_norm = np.linalg.norm(correction, axis=0)
    q_norm = np.linalg.norm(queries, axis=-1)
    return rank, [(float(t), float(e / t) if t > 1e-12 else None,
                    float(d / q) if q > 0 else None) for t, e, d, q in zip(teacher_norm, error_norm, change_norm, q_norm)]


def layer_bounds(query, keys, mask, native, donor, rows):
    if (query.shape[0] != 1 or tuple(query.shape[1:]) != (51, 16, 128)
            or tuple(keys.shape[2:]) != (2, 128) or native.shape != donor.shape
            or tuple(mask.shape) != (1, 51, keys.shape[1]) or mask.dtype != np.bool_):
        raise ValueError(f"Unexpected measured attention shapes: {query.shape}, {keys.shape}, {mask.shape}")
    prefix = native.shape[1]
    require(keys.shape[1] == prefix + 51 and np.array_equal(native, keys[:, :prefix]),
            "The repeated prefix keys do not match the original attention input")
    groups = {}
    for row in rows:
        groups.setdefault(mask[0, row].tobytes(), []).append(row)
    measured = []
    scale = np.sqrt(128.0)
    for group in groups.values():
        valid = mask[0, group[0]]
        require(bool(valid.any()), "No valid original attention positions")
        for kv in (0, 1):
            q = query[0, group, kv*8:(kv+1)*8, :].reshape(-1, 128).astype(np.float64)
            delta = donor[0, :, kv].astype(np.float64) - native[0, :, kv].astype(np.float64)
            b = np.zeros((keys.shape[1], len(q)), dtype=np.float64)
            b[:prefix] = (delta @ q.T) / scale
            rank, values = bounds(keys[0, valid, kv].astype(np.float64) / scale, b[valid], q)
            for j, (t, e, d) in enumerate(values):
                measured.append({"action_row": group[j // 8], "head": kv*8 + j % 8, "key_rank": rank,
                                 "valid_prefix_keys": int(valid[:prefix].sum()), "valid_suffix_keys": int(valid[prefix:].sum()),
                                 "teacher_norm": t, "relative_residual_floor": e, "minimum_q_change_ratio": d})
    return measured


def measure(server, record, inputs, torch, device, donor, rows):
    model = server.vla.model
    backbone = model.qwenvl_with_expert
    original, attention = model.predict_velocity, backbone.attention_interface
    results, calls = [], 0

    def predict(state, pad, cache, actions, expert_images, time):
        nonlocal calls
        step = calls
        calls += 1
        if step not in STEPS:
            return original(state, pad, cache, actions, expert_images, time)
        require(torch.equal(pad, donor["pad_masks"]), "The hot prefix masks do not match")
        validate_cache(cache)
        cursor = -1

        def observe(query, key, value, mask):
            nonlocal cursor
            cursor += 1
            if cursor in LAYERS:
                native, changed = cache[cursor]["key_states"], donor["cache"][cursor]["key_states"]
                numbers = layer_bounds(replay.tensor_array(query), replay.tensor_array(key), mask.detach().cpu().numpy(),
                                       replay.tensor_array(native), replay.tensor_array(changed), rows)
                results.append({"layer": cursor, "euler": step, "per_row_head": numbers})
            return attention(query, key, value, mask)

        with patch.object(backbone, "attention_interface", observe):
            value = original(state, pad, cache, actions, expert_images, time)
        require(cursor == 35, "Expected 36 layers in original suffix pass")
        return value

    with patch.object(model, "predict_velocity", predict):
        actions, _ = replay.replay_once(server, record, inputs, (), torch, np, device, False)
    require(calls == replay.DENOISE_STEPS and len(results) == len(STEPS) * len(LAYERS), "Missing a selected observation")
    return actions, results


def run(args):
    import torch

    out, inverse = args.output.resolve(), args.inverse.resolve()
    require(not out.exists(), "Choose a new logit-probe directory")
    report = read_object(inverse / "prefix_probe_result.json")
    require(report["mode"] == "repair_keys" and report["original_sha256"] == replay.SOURCE_SHA,
            "Expected measured inverse-key controls")
    rows = {(v["rise_seed"], v["comparator_seed"], v["noise_source"]): v for v in report["draws"]}
    _, verified = audit_development(args.capture.resolve(), [TASK], 32)
    prepared = []
    for rise, comparator in CASES:
        records = [verified[(TASK, seed, 1)] for seed in (comparator, rise)]
        obs = [replay.load_observation(row, np) for row in records]
        prepared.append((rise, comparator, records, obs))

    server, device, revision = original_policy(args.lingbot_root, args.checkpoint, torch)
    out.mkdir(parents=True)
    results = []
    for rise, comparator, records, obs in prepared:
        for noise, noise_record in enumerate(records):
            row = rows[rise, comparator, noise]
            require(row["same_source_byte_exact"] and row["full_cache_matches_direct_image_change_byte_exact"],
                    "Inverse-key controls failed")
            file = inverse / row["raw_command_archive"]
            require(replay.hash_file(file) == row["raw_command_sha256"], "Previous actions have changed")
            reference, donor = run_branch(server, noise_record, assemble(obs, (0, 1, 1, noise)), torch, device)
            late = (5, 6) if row["shared_executed_commands"] == 6 else (6, 7, 8, 9)
            native, numbers = measure(server, noise_record, assemble(obs, (1, 1, 1, noise)), torch, device, donor, late)
            with np.load(file, allow_pickle=False) as old:
                require(old["native"].tobytes() == native.tobytes()
                        and old["direct_image_change"].tobytes() == reference.tobytes(), "Observed native actions changed")
            results.append({"rise_seed": rise, "comparison_seed": comparator, "noise_source": noise,
                            "shared_executed_commands": row["shared_executed_commands"], "native_exact": True,
                            "observations": numbers})
            print(f"Verified and projected real key teacher {rise}/{comparator} draw {noise}", flush=True)
    write_report({"schema": "wsp-alarmclock-query-logit-floor-v1", "checkpoint": replay.SOURCE_SHA,
                  "lingbot_revision": revision, "captured_eulers_zero_based": STEPS, "cases": results},
                 out / "query_logit_floor.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "inverse", "lingbot-root", "checkpoint", "output"):
        ap.add_argument(f"--{name}", type=Path, required=True)
    run(ap.parse_args())
