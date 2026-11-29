#!/usr/bin/env python3
"""Recover two disjoint sets of exact V3 weight endpoints for a Mug ablation."""

import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

from summarize import CHECKPOINT_SHA, require, write_report

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase2"))
from paired_eval import hash_file
from weight_delta import CHANGE_DTYPE, FORMAT, np
from weight_edit import MODEL, apply_block, bf16_values, load_plan


V3_PATCH_SHA = "bb5c858291d72e3d30d57351b3ad12eddcf8ec337ad724e446c807b77ae91bba"
V3_MODEL_SHA = "3f0b5cb2a816f09d1f6ed007f3af45c92eb839ae167f917103e4bfe64464148b"
TENSOR = "model.action_out_proj.weight"
GROUPS = {"mug_only": (96, 741), "remove_mug": (338, 653)}


def v3_readout_words(path):
    require(hash_file(path) == V3_PATCH_SHA, "Unexpected V3 source delta")
    with np.load(path, allow_pickle=False) as patch:
        metadata = json.loads(patch["metadata"].tobytes())
        changes = patch["changes"]
    receipt = metadata["edit_receipt"]
    require(metadata["format"] == FORMAT and changes.dtype == CHANGE_DTYPE
            and receipt["base"]["files"][MODEL]["sha256"] == CHECKPOINT_SHA
            and receipt["output"]["files"][MODEL]["sha256"] == V3_MODEL_SHA
            and set(receipt["tensor_diffs"]) == {TENSOR}, "V3 provenance differs")
    tensor = receipt["tensor_diffs"][TENSOR]
    height, width = tensor["shape"]
    offset = (tensor["file_byte_offsets"][0] - metadata["data_start"]) // 4
    positions = changes["position"].astype(np.int64) - offset
    rows, columns = np.divmod(positions, width)
    require((height, width) == (75, 768) and len(changes) == metadata["change_count"] == 292
            and np.all((rows >= 0) & (rows < height)) and not np.isin(rows, (14, 15)).any()
            and len(np.unique(positions)) == len(changes), "Unexpected V3 readout coordinates")
    return (height, width), positions, rows, columns, changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v3-delta", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    (height, width), positions, rows, columns, changes = v3_readout_words(args.v3_delta)
    original = np.zeros(height * width, dtype="<u4")
    original[positions] = changes["base_bits"]
    recombined = original.copy()
    descriptor = SimpleNamespace(tensors={TENSOR: SimpleNamespace(shape=(height, width))})
    args.output.mkdir(parents=True, exist_ok=True)
    provenance = {}
    for name, group in GROUPS.items():
        mask = np.isin(columns, group)
        selected = changes[mask]
        require(len(selected) == 146 and len(np.unique(rows[mask])) == 73, "Incomplete V3 component")
        endpoints = selected["edited_bits"].copy().view("<f4")
        entries = [{"index": [int(r), int(c)], "value": float(w)}
                   for r, c, w in zip(rows[mask], columns[mask], endpoints)]
        output = args.output / f"{name}.json"
        write_report({"version": 1, "base_sha256": CHECKPOINT_SHA,
                      "description": f"Exact historical V3 endpoints on readout columns {group}.",
                      "edits": [{"tensor": TENSOR, "op": "sparse_set", "entries": entries}]}, output)
        _, _, edits, _ = load_plan(output, descriptor)
        trial = original.copy()
        apply_block(trial.view("<f4"), 0, width, edits[TENSOR])
        require(np.array_equal(np.flatnonzero(trial != original), positions[mask])
                and np.array_equal(trial[positions[mask]], selected["edited_bits"]), "Plan endpoints drifted")
        apply_block(recombined.view("<f4"), 0, width, edits[TENSOR])
        before = bf16_values(selected["base_bits"].copy().view("<f4"))
        after = bf16_values(endpoints)
        provenance[name] = {"columns": group, "plan_sha256": hash_file(output), "fp32_words": len(selected),
                            "bf16_words": int(np.count_nonzero(before != after)),
                            "bf16_l2": float(np.linalg.norm(after - before))}
    require(np.array_equal(np.flatnonzero(recombined != original), positions)
            and np.array_equal(recombined[positions], changes["edited_bits"]), "V3 components did not recompose")
    write_report({"schema": "wsp-v3-mug-cut-v1", "source_model_sha256": V3_MODEL_SHA,
                  "source_patch_sha256": V3_PATCH_SHA, "base_sha256": CHECKPOINT_SHA,
                  "plans": provenance, "bitwise_recomposes_original_v3": True,
                  "checkpoint_materialized": False, "simulator_rollouts": 0}, args.output / "receipt.json")


if __name__ == "__main__":
    main()
