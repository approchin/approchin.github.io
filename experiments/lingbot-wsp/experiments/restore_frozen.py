#!/usr/bin/env python3
"""Restore a frozen WSP edit from the official checkpoint on CPU."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
RECIPES = HERE / "recipes"
sys.path.insert(0, str(HERE / "phase2"))

import weight_edit as weights


def catalog():
    manifest = weights.load_json((RECIPES / "manifest.json").read_bytes())
    if manifest["schema"] != "lingbot-wsp-frozen-recipes-v1":
        raise ValueError("Unknown frozen recipe manifest")
    return manifest


def load_recipe(manifest, name):
    entry = manifest["recipes"][name]
    path = RECIPES / f"{name}.npz"
    expected = {"bytes": entry["bytes"], "sha256": entry["patch_sha256"]}
    if weights.file_info(path) != expected:
        raise ValueError(f"Recipe file hash differs: {name}")
    if weights.np is None:
        raise RuntimeError("Install NumPy before opening frozen recipes")
    np = weights.np
    with np.load(path, allow_pickle=False) as data:
        if sorted(data.files) != ["offsets", "xor_words"]:
            raise ValueError(f"Unexpected recipe members: {name}")
        offsets, masks = data["offsets"], data["xor_words"]
    model = manifest["base"]["model.safetensors"]
    if (offsets.shape != (entry["changed_fp32_words"],) or offsets.shape != masks.shape
            or not offsets.size or offsets.dtype != np.dtype("<u8") or masks.dtype != np.dtype("<u4")
            or np.any(masks == 0) or np.any(offsets[1:] <= offsets[:-1])
            or np.any(offsets < manifest["data_start"]) or np.any(offsets > model["bytes"] - 4)
            or np.any((offsets - manifest["data_start"]) % 4)):
        raise ValueError(f"Invalid F32 word mask: {name}")
    return entry, offsets, masks


def restore(manifest, name, base_dir, output_dir, reverse):
    from materialize_sparse_exploration import publish_checkpoint

    entry, offsets, masks = load_recipe(manifest, name)
    base = weights.checkpoint(base_dir)
    model = manifest["base"][weights.MODEL]
    if (base.size, base.data_start, base.header_sha256) != (
        model["bytes"], manifest["data_start"], manifest["header_sha256"]
    ):
        raise ValueError("The source file differs from the frozen checkpoint's tensor layout")
    for config in weights.CONFIGS:
        if weights.file_info(base.directory / config) != manifest["base"][config]:
            raise ValueError(f"Official checkpoint configuration hash differs: {config}")

    np = weights.np
    words = np.memmap(base.model, mode="r", dtype="<u4", offset=base.data_start)
    before = words[((offsets - base.data_start) // 4).astype(np.intp)]
    del words
    replacements = [(int(offset), int(new), int(old))
                    for offset, old, new in zip(offsets, before, before ^ masks)]
    source, destination = model["sha256"], entry["model_sha256"]
    if reverse:
        source, destination = destination, source
    output = output_dir.resolve()
    # The existing writer streams and hashes both files, verifies every changed
    # word, and only publishes the new directory after both endpoint checks.
    publish_checkpoint(base, output, replacements, source, entry["patch_sha256"], destination, frozen_recipe=name)
    return {"checkpoint_dir": str(output), "model_sha256": destination,
            "changed_fp32_words": len(replacements), "reversed": reverse}


def main():
    manifest = catalog()
    choices = sorted(manifest["recipes"])
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="List all verified recipe endpoint hashes")
    sub.add_parser("verify-recipes", help="Check every packaged recipe and its sparse layout")
    overlap = sub.add_parser("overlap", help="Compare two frozen FP32 edit supports")
    overlap.add_argument("left", choices=choices)
    overlap.add_argument("right", choices=choices)
    sha = sub.add_parser("sha", help="Print an endpoint SHA-256")
    sha.add_argument("recipe", choices=["original", *choices])
    run = sub.add_parser("restore", help="Write and verify a new checkpoint directory")
    run.add_argument("recipe", choices=choices)
    run.add_argument("--base-dir", type=Path, required=True)
    run.add_argument("--output-dir", type=Path, required=True)
    run.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    if args.command == "list":
        print("recipe\tmodel_sha256\tchanged_fp32_words\tchanged_bf16_words")
        print(f"original\t{manifest['base'][weights.MODEL]['sha256']}\t0\t0")
        for name in choices:
            row = manifest["recipes"][name]
            print(f"{name}\t{row['model_sha256']}\t{row['changed_fp32_words']}\t{row['changed_bf16_words']}")
    elif args.command == "verify-recipes":
        for name in choices:
            load_recipe(manifest, name)
        print(f"Verified {len(choices)} frozen recipe files.")
    elif args.command == "overlap":
        _, left, left_masks = load_recipe(manifest, args.left)
        _, right, right_masks = load_recipe(manifest, args.right)
        common, lx, rx = weights.np.intersect1d(left, right, assume_unique=True, return_indices=True)
        report = {"left": args.left, "right": args.right, "shared_fp32_words": int(common.size),
                  "shared_words_with_different_edits": int(weights.np.count_nonzero(left_masks[lx] != right_masks[rx]))}
        print(weights.encode_json(report), end="")
    elif args.command == "sha":
        print(manifest["base"][weights.MODEL]["sha256"] if args.recipe == "original"
              else manifest["recipes"][args.recipe]["model_sha256"])
    else:
        if args.output_dir.is_symlink():
            parser.error("Provide a new checkpoint directory")
        receipt = restore(manifest, args.recipe, args.base_dir, args.output_dir, args.reverse)
        print(weights.encode_json(receipt), end="")


if __name__ == "__main__":
    main()
