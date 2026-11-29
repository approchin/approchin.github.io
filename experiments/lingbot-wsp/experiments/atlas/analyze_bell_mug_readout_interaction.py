#!/usr/bin/env python3
"""Measure the Bell and isolated Mug edits on recorded original activation states."""

import argparse
from collections import defaultdict
import io
import json
from pathlib import Path
import stat
import struct

from analyze_bell_clock_readout_interaction import measure_case
from analyze_bell_frozen_hidden_delta import OBSERVED_SCOPES, load_edit, probe, read_actuator, sha
from stage_hanging_mug_v3_ablation import GROUPS, TENSOR, V3_PATCH_SHA, bf16_values, np, v3_readout_words
from summarize import CHECKPOINT_SHA, read_object, require, write_report

from replay_probe import MODEL_TO_ROBOT


def load_mug_projection(delta, checkpoint):
    require(not stat.S_IMODE(checkpoint.stat().st_mode) & 0o222, "Use the read-only official checkpoint")
    shape, positions, _, columns, changes = v3_readout_words(delta)
    with checkpoint.open("rb") as weights:
        size, = struct.unpack("<Q", weights.read(8))
        require(0 < size < 16 * 1024**2, "Malformed safetensors header")
        header = json.loads(weights.read(size))
        item = header[TENSOR]
        start, stop = item["data_offsets"]
        require(item["dtype"] == "F32" and tuple(item["shape"]) == shape
                and np.array_equal(8 + size + start + 4 * positions, 229096 + 4 * changes["position"]),
                "Mug patch coordinates are not from the original readout")
        weights.seek(8 + size + start)
        base = np.frombuffer(weights.read(stop - start), dtype="<f4").reshape(shape)
        bias = np.zeros(shape[0], dtype="<f4")
        bias_header = header.get("model.action_out_proj.bias")
        if bias_header:
            require(bias_header["dtype"] == "F32" and bias_header["shape"] == [shape[0]], "Unexpected readout bias")
            low, high = bias_header["data_offsets"]
            weights.seek(8 + size + low)
            bias = np.frombuffer(weights.read(high - low), dtype="<f4")
    require(np.array_equal(base.reshape(-1)[positions].view("<u4"), changes["base_bits"]),
            "Archived Mug original words differ from the checkpoint")
    mug = np.isin(columns, GROUPS["mug_only"])
    edited = base.copy()
    edited.reshape(-1).view("<u4")[positions[mug]] = changes["edited_bits"][mug]
    active = list(MODEL_TO_ROBOT)
    base_bf, edited_bf = (bf16_values(matrix)[active].astype(np.float64) for matrix in (base, edited))
    return base_bf, edited_bf, bf16_values(bias)[active].astype(np.float64)


def analyze(args):
    proof = read_object(args.tensor_proof)
    bell = load_edit(args.bilateral_bundle, proof)
    actuator = read_actuator(args.checkpoint, args.norm_stats, args.urdf)
    projection = load_mug_projection(args.v3_delta, args.checkpoint)
    require(np.array_equal(actuator["readout"], projection[0]), "Original native readout differs")
    unique = {}
    for location in args.probe:
        with probe(location) as read:
            manifest = json.loads(read("probe_manifest.json"))
            require(manifest["original_sha256"] == CHECKPOINT_SHA and manifest["scope"] in OBSERVED_SCOPES
                    and manifest["device"] == "NVIDIA L4" and manifest["raw_action_token_start"] == 0,
                    "Use observed development states on the native original")
            for row in manifest["recordings"]:
                identity = tuple(row[k] for k in ("task", "scene_seed", "chunk_index", "activation_sha256"))
                if identity in unique:
                    continue
                packed = read(row["activation_artifact"])
                require(row["saved_actions_exact"] and row["activation_sha256"] == sha(packed),
                        "Original activation record has changed")
                with np.load(io.BytesIO(packed), allow_pickle=False) as data:
                    measured = measure_case(row, data, manifest["raw_signal_keys"], bell, actuator, projection)
                unique[identity] = {name.replace("clock", "mug"): value for name, value in measured.items()}
    groups = defaultdict(list)
    for row in unique.values():
        groups[(row["task"], row["query"], row["original_success"])].append(row)
    fields = ("mug_effect_normalized_velocity_rms", "bell_effect_normalized_velocity_rms",
              "interaction_fraction_of_individual_velocity_rms_sum", "active_wrist_mug_max_xyz_mm",
              "inactive_wrist_mug_max_xyz_mm", "active_wrist_interaction_max_xyz_mm")
    return {"schema": "wsp-observed-bell-mug-readout-interaction-v1", "original_sha256": CHECKPOINT_SHA,
            "bell_checkpoint_sha256": proof["edited_sha256"], "mug_patch_sha256": V3_PATCH_SHA,
            "mug_component_columns": GROUPS["mug_only"], "observations": len(unique),
            "scope": "Frozen original development activations and local readout arithmetic. Wrist motion is a fixed-state FK estimate.",
            "new_policy_calls": 0, "new_official_outcomes": 0, "rows": list(unique.values()),
            "groups": [{"task": task, "query": q, "original_success": success, "observations": len(rows),
                        **{f"{key}_median": float(np.median([r[key] for r in rows if r[key] is not None]))
                           if any(r[key] is not None for r in rows) else None for key in fields}}
                       for (task, q, success), rows in sorted(groups.items())]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bilateral-bundle", "tensor-proof", "v3-delta", "checkpoint", "norm-stats", "urdf", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--probe", type=Path, action="append", required=True)
    args = parser.parse_args()
    write_report(analyze(args), args.output)


if __name__ == "__main__":
    main()
