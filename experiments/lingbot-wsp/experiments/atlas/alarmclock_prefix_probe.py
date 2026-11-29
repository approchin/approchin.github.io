#!/usr/bin/env python3
"""Trace image-sensitive action changes through the frozen model's prefix cache."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from alarmclock_observation_probe import TASK, assemble
from alarmclock_readout_ablation import tcp_points
from audit_capture import audit_development, replay
from measure_alarmclock import arms_from_urdf
from probe_phase import original_policy
from summarize import read_object, require, write_report


PAIRS = ((3300014, 3300013), (3300037, 3300024), (3300018, 3300029), (3300006, 3300027))
GROUPS = {"layers_0_to_17": tuple(range(18)), "layers_18_to_35": tuple(range(18, 36))}
CACHE_FIELDS = frozenset(("key_states", "value_states"))
LATE_COMPONENTS = {
    "late_keys": (GROUPS["layers_18_to_35"], ("key_states",)),
    "late_values": (GROUPS["layers_18_to_35"], ("value_states",)),
    **{f"layers_{start}_to_{start + 5}": (tuple(range(start, start + 6)), CACHE_FIELDS)
       for start in (18, 24, 30)},
}
REPAIR_COMPONENTS = {"late_keys": LATE_COMPONENTS["late_keys"],
                     "keys_30_to_35": (tuple(range(30, 36)), ("key_states",))}


def validate_cache(cache):
    require(isinstance(cache, dict) and set(cache) == set(range(36)), "Expected the pinned 36-layer prefix cache")
    for layer in cache.values():
        require(set(layer) == CACHE_FIELDS and layer["value_states"].shape == layer["key_states"].shape,
                "Unexpected key/value cache schema")


def run_branch(server, record, inputs, torch, device, replacement=None, layers=(), fields=CACHE_FIELDS):
    model = server.vla.model
    original = model.predict_velocity
    calls = 0
    captured = {}

    def predict(state, pad_masks, cache, actions, expert_images, time):
        nonlocal calls
        calls += 1
        if calls == 1:
            validate_cache(cache)
            captured["pad_masks"] = pad_masks.detach().clone()
            captured["expert_images_present"] = expert_images is not None
            if replacement is None:
                captured["cache"] = {i: {key: value.detach().clone() for key, value in actor.items()}
                                     for i, actor in cache.items()}
            else:
                require(torch.equal(pad_masks, replacement["pad_masks"]), "Prefix pad masks differ for a cache transplant")
                for i in layers:
                    require(all(cache[i][k].shape == replacement["cache"][i][k].shape
                                and cache[i][k].dtype == replacement["cache"][i][k].dtype for k in fields),
                            "Prefix cache tensors cannot be matched by position and dtype")
        cache_in = cache if replacement is None else {**cache, **{
            i: {**cache[i], **{key: replacement["cache"][i][key] for key in fields}} for i in layers}}
        return original(state, pad_masks, cache_in, actions, expert_images, time)

    with patch.object(model, "predict_velocity", predict):
        commands, _ = replay.replay_once(server, record, inputs, (), torch, np, device, False)
    require(calls == replay.DENOISE_STEPS, "Cache handling did not cover all original Euler calls")
    return commands, captured


def effect_mm(commands, arms, arm, prefix):
    last_start = 5 if prefix == 9 else 4
    z = tcp_points(commands, arms)[tuple(arms).index(arm), :, 2]
    return float((z[last_start:prefix].mean() - z[0]) * 1000)


def run(args):
    import torch

    out = args.output.resolve()
    require(not out.exists(), "Choose a new output directory for prefix analysis")
    cross = read_object(args.cross / "observation_probe_result.json")
    require(cross["schema"] == "wsp-alarmclock-offline-observation-cross-v1" and cross["original_sha256"] == replay.SOURCE_SHA,
            "Expected the observed fixed-original cue-cross data")
    ledger = {(row["rise_seed"], row["comparator_seed"]): row for row in cross["pairs"]}
    _, verified = audit_development(args.capture.resolve(), [TASK], 32)
    arms = arms_from_urdf(args.urdf)
    prepared = []
    for rise, comparator in PAIRS:
        # Keep comparator state and instruction fixed, including in the direct image-swap reference.
        records = [verified[(TASK, seed, 1)] for seed in (comparator, rise)]
        observations = [replay.load_observation(rec, np) for rec in records]
        pair = ledger[rise, comparator]
        archive = args.cross / pair["commands_archive"]
        require(replay.hash_file(archive) == pair["commands_sha256"], "Crossed command archive changed")
        with np.load(archive, allow_pickle=False) as f:
            crossed = {tuple(bits): values for bits, values in zip(f["inputs"], f["commands"], strict=True)}
        prepared.append((rise, comparator, records, observations, pair, crossed))

    server, device, revision = original_policy(args.lingbot_root, args.checkpoint, torch)
    out.mkdir(parents=True)
    evidence = []
    variants = {"halves": {name: (layers, CACHE_FIELDS) for name, layers in GROUPS.items()},
                "late_components": LATE_COMPONENTS, "repair_keys": REPAIR_COMPONENTS}
    groups = variants[args.mode]
    recipient = int(args.mode == "repair_keys")
    for rise, comparator, records, observations, pair, crossed in prepared:
        for noise_source in (0, 1):
            record = records[noise_source]
            recipient_bits = (recipient, recipient, recipient, noise_source)
            changed_bits = (1 - recipient, recipient, recipient, noise_source)
            recipient_inputs = assemble(observations, recipient_bits)
            changed_inputs = assemble(observations, changed_bits)
            base, original_cache = run_branch(server, record, recipient_inputs, torch, device)
            changed, donor_cache = run_branch(server, record, changed_inputs, torch, device)
            require(base.tobytes() == crossed[recipient_bits].tobytes()
                    and changed.tobytes() == crossed[changed_bits].tobytes(),
                    "The new unmodified model does not match both archived crossed-cue references byte for byte")
            require(torch.equal(original_cache["pad_masks"], donor_cache["pad_masks"]),
                    "The fixed-instruction prefill has a mismatched prefix mask")
            all_layers = tuple(range(36))
            sham, _ = run_branch(server, record, recipient_inputs, torch, device, original_cache, all_layers)
            full, _ = run_branch(server, record, recipient_inputs, torch, device, donor_cache, all_layers)
            sham_exact = sham.tobytes() == base.tobytes()
            full_exact = full.tobytes() == changed.tobytes()
            results = {"native": base, "direct_image_change": changed, "same_source_sham": sham, "all_layers": full}
            if sham_exact and full_exact:
                for name, (layers, fields) in groups.items():
                    results[name], _ = run_branch(server, record, recipient_inputs, torch, device, donor_cache, layers, fields)
            prefix = pair["shared_executed_commands"]
            arm = pair["arm"]
            shifted = {name: effect_mm(cmd, arms, arm, prefix) for name, cmd in results.items()}
            native = shifted["native"]
            artifact = out / f"prefix_{comparator}_{rise}_{noise_source}.npz"
            with artifact.open("xb") as stream:
                np.savez_compressed(stream, **results)
            evidence.append({"comparator_seed": comparator, "rise_seed": rise, "arm": arm,
                             "recipient_seed": (comparator, rise)[recipient],
                             "group_kind": pair["group_kind"], "shared_executed_commands": prefix,
                             "noise_seed": record.query["noise"]["seed"], "noise_sha256": record.query["noise"]["sha256"],
                             "noise_source": noise_source, "prefix_tokens": int(original_cache["pad_masks"].shape[-1]),
                             "expert_images_present": original_cache["expert_images_present"],
                             "matched_reference_fixed_input_actions": True, "same_source_byte_exact": sham_exact,
                             "full_cache_matches_direct_image_change_byte_exact": full_exact,
                             "late_relative_to_first_tcp_mm": shifted,
                             "delta_from_native_mm": {name: value - native for name, value in shifted.items()},
                             "raw_command_archive": artifact.name, "raw_command_sha256": replay.hash_file(artifact)})
            print(f"Measured prefix path {rise}/{comparator} draw {noise_source}: sham={sham_exact} full={full_exact}", flush=True)
    write_report({"schema": "wsp-alarmclock-prefix-cache-v1", "purpose": "offline conditional mediation probe",
                  "original_sha256": replay.SOURCE_SHA, "lingbot_revision": revision,
                  "note": "Partial cache bundles mix observed prefixes at different layers while leaving query state, language and noise fixed.",
                  "mode": args.mode, "layer_groups": {name: layers for name, (layers, _) in groups.items()},
                  "cache_fields": {name: sorted(fields) for name, (_, fields) in groups.items()},
                  "draws": evidence}, out / "prefix_probe_result.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "cross", "urdf", "lingbot-root", "checkpoint", "output"):
        ap.add_argument(f"--{name}", type=Path, required=True)
    ap.add_argument("--mode", choices=("halves", "late_components", "repair_keys"), default="halves")
    run(ap.parse_args())
