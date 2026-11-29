#!/usr/bin/env python3
"""Publish an exploratory sparse weight edit with one full source-file pass."""

import argparse
import hashlib
import os
from pathlib import Path
import struct
import tempfile

import numpy as np

import weight_edit as weights


SCHEMA = "wsp-single-pass-sparse-exploration-v1"


def copy_weights(base, target, replacements):
    """Hash and copy every untouched byte, writing only the specified F32 words."""
    original, candidate = hashlib.sha256(), hashlib.sha256()
    offsets, before, after = [], [], []
    with base.model.open("rb") as source, target.open("xb") as output:
        def copy_span(end):
            while source.tell() < end:
                block = weights.read_exact(source, min(weights.READ_BLOCK, end - source.tell()))
                original.update(block)
                candidate.update(block)
                output.write(block)

        for offset, new, expected_old in replacements:
            if not base.data_start <= offset <= base.size - 4 or offset < source.tell():
                raise ValueError("Sparse positions must be disjoint checkpoint tensor words")
            copy_span(offset)
            raw = weights.read_exact(source, 4)
            old = struct.unpack("<I", raw)[0]
            if expected_old is not None and old != expected_old:
                raise ValueError(f"Source word differs from the reversible patch at {offset}")
            replacement = struct.pack("<I", new)
            original.update(raw)
            candidate.update(replacement)
            output.write(replacement)
            if old != new:
                offsets.append(offset)
                before.append(old)
                after.append(new)

        copy_span(base.size)
        output.flush()
        os.fsync(output.fileno())
    weights.require_same_file(base.model, base.identity)
    return original.hexdigest(), candidate.hexdigest(), offsets, before, after


def checkpoint_receipt(base, output, config_info, base_sha, candidate_sha, plan_sha):
    def files(digest):
        return {**config_info, weights.MODEL: {"bytes": base.size, "sha256": digest}}

    return {"schema": SCHEMA, "scope": "exploratory_sparse_materialization",
            "plan_sha256": plan_sha, "base": {"files": files(base_sha)},
            "output": {"checkpoint_dir": str(output), "files": files(candidate_sha)},
            "rollback": {"checkpoint_dir": str(base.directory), "model_sha256": base_sha}}


def publish_checkpoint(base, output, replacements, expected_source, plan_sha, expected_destination=None, *, frozen_recipe=None):
    if os.path.lexists(output) or output.is_relative_to(base.directory) or output == base.directory:
        raise ValueError("Use a new checkpoint directory outside the source")
    output.parent.mkdir(parents=True, exist_ok=True)
    configs = {name: weights.file_info(base.directory / name) for name in weights.CONFIGS}
    with tempfile.TemporaryDirectory(prefix=".wsp-one-pass-", dir=output.parent) as temporary:
        stage = Path(temporary)
        result = copy_weights(base, stage / weights.MODEL, replacements)
        original, candidate, offsets, _, _ = result
        if original != expected_source or (expected_destination is not None and candidate != expected_destination):
            raise ValueError("Streamed checkpoint digest differs from the expected endpoint")
        if not offsets:
            raise ValueError("No weight word changed")
        for name, info in configs.items():
            raw = (base.directory / name).read_bytes()
            if hashlib.sha256(raw).hexdigest() != info["sha256"]:
                raise ValueError(f"Configuration changed during materialization: {name}")
            (stage / name).write_bytes(raw)
        receipt = checkpoint_receipt(base, output, configs, original, candidate, plan_sha)
        if frozen_recipe is not None:
            receipt["frozen_public_recipe"] = frozen_recipe
        (stage / weights.RECEIPT).write_text(weights.encode_json(receipt), encoding="utf-8")
        weights.publish(stage, output)
    return result


def materialize(args):
    base = weights.checkpoint(args.base_dir)
    plan_path = args.plan.resolve()
    plan_raw = plan_path.read_bytes()
    plan, plan_sha, edits, assets = weights.load_plan(plan_path, base)
    if hashlib.sha256(plan_raw).hexdigest() != plan_sha:
        raise ValueError("The edit plan changed while opening it")
    if assets or any(op["op"] != "sparse_set" for operations in edits.values() for op in operations):
        raise ValueError("The fast exploration writer takes only inline sparse_set plans")
    entries = {}
    for name, operations in edits.items():
        start = base.tensors[name].start
        for operation in operations:
            entries.update((start + 4 * int(p), int(bits)) for p, bits in
                           zip(operation["positions"], operation["values"].view("<u4")))
    output = args.output_dir.resolve()
    if os.path.lexists(args.output_dir) or output.is_relative_to(base.directory):
        raise ValueError("Use a new candidate directory outside the original")
    output.mkdir(parents=True)
    replacements = [(offset, value, None) for offset, value in sorted(entries.items())]
    base_sha, candidate_sha, offsets, before, after = publish_checkpoint(
        base, output / "checkpoint", replacements, plan["base_sha256"].lower(), plan_sha)
    before_bits, after_bits = np.array(before, dtype="<u4"), np.array(after, dtype="<u4")
    patch = output / "candidate_delta.npz"
    metadata = {"schema": SCHEMA, "base_sha256": base_sha, "edited_sha256": candidate_sha,
                "plan_sha256": plan_sha, "changed_words": len(offsets)}
    with patch.open("xb") as stream:
        np.savez_compressed(stream, metadata=np.frombuffer(weights.encode_json(metadata).encode(), dtype=np.uint8),
                            offsets=np.array(offsets, dtype="<i8"), before=before_bits, after=after_bits)
    (output / "edit_plan.json").write_bytes(plan_raw)
    bf_before = weights.bf16_values(before_bits.view("<f4")).view("<u4")
    bf_after = weights.bf16_values(after_bits.view("<f4")).view("<u4")
    receipt = {**metadata, "patch_sha256": weights.file_info(patch)["sha256"],
               "patch_bytes": patch.stat().st_size, "bf16_changed_words": int(np.count_nonzero(bf_before != bf_after)),
               "checkpoint_dir": str(output / "checkpoint"), "changed_tensors": sorted(edits)}
    stage = output / ".candidate_receipt.pending"
    stage.write_text(weights.encode_json(receipt), encoding="utf-8")
    stage.replace(output / "candidate_receipt.json")
    return receipt


def restore(args):
    base = weights.checkpoint(args.base_dir)
    with np.load(args.patch, allow_pickle=False) as patch:
        metadata = weights.load_json(patch["metadata"].tobytes())
        offsets, before, after = (patch[key] for key in ("offsets", "before", "after"))
    if (metadata["schema"] != SCHEMA or offsets.shape != before.shape or offsets.shape != after.shape
            or offsets.ndim != 1 or len(offsets) != metadata["changed_words"]
            or offsets.dtype != np.dtype("<i8") or before.dtype != np.dtype("<u4") or after.dtype != np.dtype("<u4")):
        raise ValueError("Invalid reversible sparse patch")
    src, dst = metadata["base_sha256"], metadata["edited_sha256"]
    if args.reverse:
        src, dst, before, after = dst, src, after, before
    replacements = [(int(i), int(y), int(x)) for i, x, y in zip(offsets, before, after)]
    publish_checkpoint(base, args.output_dir.resolve(), replacements, src, metadata["plan_sha256"], dst)
    return {"restored_sha256": dst, "reverse": args.reverse}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("materialize")
    one.add_argument("--plan", type=Path, required=True)
    two = commands.add_parser("restore")
    two.add_argument("--patch", type=Path, required=True)
    two.add_argument("--reverse", action="store_true")
    for command in (one, two):
        command.add_argument("--base-dir", type=Path, required=True)
        command.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(weights.encode_json(materialize(args) if args.command == "materialize" else restore(args)), end="")


if __name__ == "__main__":
    main()
