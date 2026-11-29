#!/usr/bin/env python3
"""Transfer a verified WSP checkpoint edit as lossless F32 word changes.

The NPZ contains a structured `changes` array with fields `position`,
`base_bits`, and `edited_bits`, plus a UTF-8 JSON `metadata` byte array.
Positions are zero-based F32 word offsets from the safetensors data region.
Keep weight_edit.py alongside this script on both machines.

Compose ordered parent-to-child patches to publish a delta from the original
checkpoint while retaining the intermediate model and plan checksums.

The optional random-plan and sign-plan commands construct direction controls
on the same numerically changed FP32 coordinates. The sign control reflects
the edited endpoints around the original weights.
"""

from __future__ import annotations

import argparse
import errno
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import stat
import sys
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile

import weight_edit as weights


np = weights.np
FORMAT = "lingbot-wsp-f32-delta-v1"
CHANGE_MEMBER = "changes.npy"
METADATA_MEMBER = "metadata.npy"
CONTROL_METHOD = "fp32-rademacher-v1"
SIGN_METHOD = "fp32-reflection-v1"
CONTROL_NORM_RTOL = 1e-5
CHANGE_DTYPE = (None if np is None else
                np.dtype([("position", "<u8"), ("base_bits", "<u4"), ("edited_bits", "<u4")]))


def model_files(receipt, side):
    return receipt[side]["files"]


def targeted_tensors(base, receipt):
    reports = receipt["tensor_diffs"]
    tensors = sorted(reports, key=lambda name: (base.tensors[name].start, base.tensors[name].end))
    total = 0
    for name in tensors:
        tensor, report = base.tensors[name], reports[name]
        if list(tensor.shape) != report["shape"] or [tensor.start, tensor.end] != report["file_byte_offsets"]:
            raise ValueError(f"Tensor layout differs from the edit receipt: {name}")
        count = report["fp32"]["changed_bit_patterns"]
        if type(count) is not int or not 0 <= count <= tensor.elements:
            raise ValueError(f"Invalid count of changed F32 words: {name}")
        total += count
    if not tensors or total != receipt["totals"]["fp32"]["changed_bit_patterns"]:
        raise ValueError("Targeted tensor counts differ from the edit receipt totals")
    return tensors, total


def file_changes(base, candidate, receipt, tensors):
    reports = receipt["tensor_diffs"]
    with base.model.open("rb") as left, candidate.open("rb") as right:
        for name in tensors:
            tensor = base.tensors[name]
            left.seek(tensor.start)
            right.seek(tensor.start)
            first = (tensor.start - base.data_start) // 4
            written = 0
            for offset in range(0, tensor.elements, weights.FLOAT_BLOCK):
                block_words = min(weights.FLOAT_BLOCK, tensor.elements - offset)
                before = np.frombuffer(weights.read_exact(left, 4 * block_words), dtype="<u4")
                after = np.frombuffer(weights.read_exact(right, 4 * block_words), dtype="<u4")
                indices = np.flatnonzero(before != after)
                if indices.size:
                    records = np.empty(indices.size, dtype=CHANGE_DTYPE)
                    records["position"] = indices + first + offset
                    records["base_bits"] = before[indices]
                    records["edited_bits"] = after[indices]
                    yield records
                    written += indices.size
            if written != reports[name]["fp32"]["changed_bit_patterns"]:
                raise ValueError(f"Measured changed word count differs from the receipt: {name}")


def publish_file(stage, output):
    try:
        os.link(stage, output)
    except OSError as error:
        if error.errno not in {errno.EACCES, errno.EINVAL, errno.ENOTSUP, errno.EPERM, errno.EXDEV, errno.ENOSYS}:
            raise
        # Some mounted Drive filesystems cannot publish using a hard link.
        with stage.open("rb") as source, output.open("xb") as target:
            try:
                shutil.copyfileobj(source, target, length=weights.READ_BLOCK)
                target.flush()
            except BaseException:
                output.unlink()
                raise


def archive_output(path):
    if os.path.lexists(path):
        raise ValueError(f"Output already exists: {path}")
    output = path.resolve()
    if output.suffix != ".npz":
        raise ValueError("The output patch must have an .npz extension")
    return output


def write_archive(output, metadata, blocks, snapshots):
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".wsp-delta-", dir=output.parent) as temp:
        stage = Path(temp) / "patch.npz"
        with ZipFile(stage, "x", compression=ZIP_DEFLATED) as archive:
            with archive.open(METADATA_MEMBER, "w", force_zip64=True) as member:
                raw = weights.encode_json(metadata).encode("utf-8")
                np.lib.format.write_array(member, np.frombuffer(raw, dtype="u1"),
                                          version=(2, 0), allow_pickle=False)
            with archive.open(CHANGE_MEMBER, "w", force_zip64=True) as member:
                total = metadata["change_count"]
                np.lib.format.write_array_header_2_0(member, {
                    "descr": np.lib.format.dtype_to_descr(CHANGE_DTYPE), "fortran_order": False, "shape": (total,),
                })
                written = 0
                for records in blocks:
                    member.write(records.tobytes())
                    written += records.size
                if written != total:
                    raise ValueError("Number of written words differs from the patch metadata")
        for path, identity in snapshots.items():
            weights.require_same_file(path, identity)
        info = weights.file_info(stage)
        publish_file(stage, output)
        if weights.file_info(output) != info:
            raise ValueError("Published patch differs from the completed archive")
    return info


def pack(args):
    output = archive_output(args.output)
    base = weights.checkpoint(args.base_dir)
    candidate_dir = args.candidate_dir.resolve()
    candidate = candidate_dir / weights.MODEL
    receipt_path = candidate_dir / weights.RECEIPT
    snapshots = {path: weights.stamp(path) for path in (
        base.model, candidate, receipt_path, *(base.directory / name for name in weights.CONFIGS),
        *(candidate_dir / name for name in weights.CONFIGS),
    )}
    receipt_raw = receipt_path.read_bytes()
    receipt = weights.load_json(receipt_raw)
    print("Verifying both checkpoint files against the edit receipt", file=sys.stderr, flush=True)
    verified = weights.verify(argparse.Namespace(output_dir=candidate_dir, base_dir=base.directory))
    if receipt["rollback"]["model_sha256"] != verified["rollback_model"]["sha256"]:
        raise ValueError("Rollback hash differs from the verified base")
    tensors, total = targeted_tensors(base, receipt)
    metadata = {
        "format": FORMAT,
        "data_start": base.data_start,
        "header_with_length_sha256": base.header_sha256,
        "change_count": total,
        "source_edit_receipt_sha256": hashlib.sha256(receipt_raw).hexdigest(),
        "edit_receipt": receipt,
    }
    info = write_archive(output, metadata, file_changes(base, candidate, receipt, tensors), snapshots)
    return {"patch": str(output), "patch_sha256": info["sha256"], "patch_bytes": info["bytes"],
            "changed_words": total, "base_sha256": verified["rollback_model"]["sha256"],
            "edited_sha256": verified["edited_model"]["sha256"]}


def read_header(member, archive, dtype):
    if np.lib.format.read_magic(member) != (2, 0):
        raise ValueError(f"Unsupported array format in {member.name}")
    shape, fortran_order, storage = np.lib.format.read_array_header_2_0(member)
    if (len(shape) != 1 or type(shape[0]) is not int or shape[0] < 0 or fortran_order or storage != dtype
            or member.tell() + shape[0] * dtype.itemsize != archive.getinfo(member.name).file_size):
        raise ValueError(f"Invalid array layout in {member.name}")
    return shape[0]


def read_metadata(archive, base):
    if sorted(archive.namelist()) != sorted((METADATA_MEMBER, CHANGE_MEMBER)):
        raise ValueError("Patch archive must contain exactly the metadata and change arrays")
    with archive.open(METADATA_MEMBER) as member:
        length = read_header(member, archive, np.dtype("u1"))
        metadata = weights.load_json(weights.read_exact(member, length))
    if (not isinstance(metadata, dict) or metadata.get("format") != FORMAT
            or metadata.get("data_start") != base.data_start
            or metadata.get("header_with_length_sha256") != base.header_sha256):
        raise ValueError("Patch format or safetensors header differs from the provided input")
    receipt = metadata["edit_receipt"]
    if not isinstance(receipt, dict) or receipt.get("version") != 1 or receipt.get("command") != "apply":
        raise ValueError("Patch needs a version 1 edit receipt")
    base_hash = model_files(receipt, "base")[weights.MODEL]["sha256"]
    if (receipt["plan"]["base_sha256"].lower() != base_hash
            or receipt["rollback"]["model_sha256"] != base_hash):
        raise ValueError("Patch metadata contains conflicting base hashes")
    return metadata, receipt


def write_restored_blocks(writer, data_start, records, reverse):
    positions = records["position"]
    before, after = (("edited_bits", "base_bits") if reverse else ("base_bits", "edited_bits"))
    groups = positions // weights.FLOAT_BLOCK
    boundaries = np.flatnonzero(groups[1:] != groups[:-1]) + 1
    for selected in np.split(records, boundaries):
        first, last = int(selected["position"][0]), int(selected["position"][-1])
        start = data_start + first * 4
        writer.seek(start)
        raw = bytearray(weights.read_exact(writer, 4 * (last - first + 1)))
        actual = np.frombuffer(raw, dtype="<u4")
        local = (selected["position"] - first).astype(np.intp)
        if not np.array_equal(actual[local], selected[before]):
            raise ValueError(f"Input bits differ from the patch near F32 word {first}")
        actual[local] = selected[after]
        writer.seek(start)
        writer.write(raw)


def change_blocks(archive, base, tensors, total):
    spans = [(tensor.start, tensor.end) for tensor in (base.tensors[name] for name in tensors) if tensor.elements]
    starts = np.asarray([(start - base.data_start) // 4 for start, _ in spans], dtype="<u8")
    ends = np.asarray([(end - base.data_start) // 4 for _, end in spans], dtype="<u8")
    previous = -1
    with archive.open(CHANGE_MEMBER) as member:
        count = read_header(member, archive, CHANGE_DTYPE)
        if count != total:
            raise ValueError("Change array length differs from the edit receipt")
        for offset in range(0, count, weights.FLOAT_BLOCK):
            length = min(weights.FLOAT_BLOCK, count - offset)
            raw = weights.read_exact(member, length * CHANGE_DTYPE.itemsize)
            records = np.frombuffer(raw, dtype=CHANGE_DTYPE)
            positions = records["position"]
            if int(positions[0]) <= previous or np.any(positions[1:] <= positions[:-1]):
                raise ValueError("Patch positions must be strictly increasing")
            scope = np.searchsorted(starts, positions, side="right") - 1
            if np.any(scope < 0) or np.any(positions >= ends[scope]):
                raise ValueError("Patch positions exceed the targeted tensor ranges")
            if np.any(records["base_bits"] == records["edited_bits"]):
                raise ValueError("Patch contains an unchanged F32 word")
            yield records
            previous = int(positions[-1])


def restore_changes(archive, writer, base, tensors, total, reverse):
    for records in change_blocks(archive, base, tensors, total):
        write_restored_blocks(writer, base.data_start, records, reverse)


def reverse_receipt(receipt):
    def invert(diff):
        inverted = {**diff, "base_sha256": diff["edited_sha256"], "edited_sha256": diff["base_sha256"]}
        for dtype in ("fp32", "bf16"):
            item = diff[dtype]
            new_base, delta = item["edited_l2"], item["delta_l2"]
            inverted[dtype] = {
                **item, "base_l2": new_base, "edited_l2": item["base_l2"],
                "base_nonfinite": item["edited_nonfinite"], "edited_nonfinite": item["base_nonfinite"],
                "relative_delta_l2": delta / new_base if delta is not None and new_base else None,
            }
        return inverted

    diffs = {name: invert(diff) for name, diff in receipt["tensor_diffs"].items()}
    return {"version": 1, "command": "apply", "base": receipt["output"], "output": receipt["base"],
            "plan": {"base_sha256": model_files(receipt, "output")[weights.MODEL]["sha256"]},
            "tensor_diffs": diffs, "totals": weights.aggregate_measurements(diffs),
            "byte_audit": receipt["byte_audit"], "bf16_rounding": receipt["bf16_rounding"]}


def restore(args):
    base = weights.checkpoint(args.base_dir)
    patch = args.patch.resolve(strict=True)
    patch_identity = weights.stamp(patch)
    patch_info = weights.file_info(patch)
    if os.path.lexists(args.output_dir):
        raise ValueError(f"Output already exists: {args.output_dir}")
    output = args.output_dir.resolve()
    if any(parent.is_dir() and parent.samefile(base.directory) for parent in output.parents):
        raise ValueError("Output must be outside the input checkpoint directory")
    with ZipFile(patch) as archive:
        metadata, receipt = read_metadata(archive, base)
        tensors, total = targeted_tensors(base, receipt)
        if metadata["change_count"] != total:
            raise ValueError("Patch metadata count differs from the edit receipt")
        if args.reverse:
            receipt = reverse_receipt(receipt)
        input_files, output_files = model_files(receipt, "base"), model_files(receipt, "output")
        if input_files[weights.MODEL]["bytes"] != base.size:
            raise ValueError("Input model size differs from the patch metadata")
        for name in weights.CONFIGS:
            if input_files[name] != output_files[name] or input_files[name] != weights.file_info(base.directory / name):
                raise ValueError(f"Input checkpoint configuration differs from the patch: {name}")
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".wsp-restore-", dir=output.parent) as temp:
            stage = Path(temp)
            model = stage / weights.MODEL
            print(f"Staging {base.size:,} input bytes", file=sys.stderr, flush=True)
            copy_method = weights.clone_or_copy(base.model, model)
            if model.samefile(base.model):
                raise ValueError("Staged model must have a separate inode from the input")
            model.chmod(stat.S_IMODE(model.stat().st_mode) | stat.S_IWUSR)
            with model.open("r+b") as writer:
                restore_changes(archive, writer, base, tensors, total, args.reverse)
                writer.flush()
                os.fsync(writer.fileno())
            print("Checking full input and reconstructed checkpoint hashes", file=sys.stderr, flush=True)
            audit = weights.audit(base, model, receipt["tensor_diffs"])
            if (audit.pop("base_model") != input_files[weights.MODEL]
                    or audit.pop("edited_model") != output_files[weights.MODEL]
                    or audit != receipt["byte_audit"]):
                raise ValueError("Reconstructed checkpoint audit differs from the patch metadata")
            for name in weights.CONFIGS:
                shutil.copyfile(base.directory / name, stage / name)
                if weights.file_info(stage / name) != output_files[name]:
                    raise ValueError(f"Copied configuration differs from the patch: {name}")
            weights.require_same_file(base.model, base.identity)
            weights.require_same_file(patch, patch_identity)
            input_sha256 = input_files[weights.MODEL]["sha256"]
            output_sha256 = output_files[weights.MODEL]["sha256"]
            receipt["base"] = {**weights.model_descriptor(base), "files": input_files}
            receipt["output"] = {"checkpoint_dir": str(output), "files": output_files}
            receipt["rollback"] = {"checkpoint_dir": str(base.directory), "model_sha256": input_sha256}
            receipt["copy_method"] = copy_method
            receipt["weight_delta"] = {"patch_sha256": patch_info["sha256"], "reverse": args.reverse,
                                       "source_edit_receipt_sha256": metadata["source_edit_receipt_sha256"]}
            (stage / weights.RECEIPT).write_text(weights.encode_json(receipt), encoding="utf-8")
            weights.publish(stage, output)
    return {"checkpoint_dir": str(output), "receipt": str(output / weights.RECEIPT),
            "input_sha256": input_sha256, "model_sha256": output_sha256,
            "patch_sha256": patch_info["sha256"], "changed_words": total, "reverse": args.reverse}


def target_span(base, tensor, positions):
    first = (tensor.start - base.data_start) // 4
    lo, hi = np.searchsorted(positions, [first, first + tensor.elements])
    return first, lo, hi


def sparse_edits(base, tensors, positions, values):
    edits = []
    for name in tensors:
        tensor = base.tensors[name]
        first, lo, hi = target_span(base, tensor, positions)
        if hi == lo:
            continue
        if tensor.shape:
            flat = (positions[lo:hi] - first).astype(np.intp)
            indices = [[int(index) for index in point] for point in zip(*np.unravel_index(flat, tensor.shape))]
        else:
            indices = [[]]
        entries = [{"index": index, "value": float(value)} for index, value in zip(indices, values[lo:hi])]
        edits.append({"tensor": name, "op": "sparse_set", "entries": entries})
    return edits


def merge_changes(original, accumulated, incoming):
    positions = np.union1d(accumulated["position"], incoming["position"])
    merged = np.empty(positions.size, dtype=CHANGE_DTYPE)
    merged["position"] = positions
    merged["base_bits"] = original[positions.astype(np.intp)]
    merged["edited_bits"] = merged["base_bits"]
    for records in (accumulated, incoming):
        offsets = np.searchsorted(positions, records["position"])
        if not np.array_equal(merged["edited_bits"][offsets], records["base_bits"]):
            raise ValueError("Patch word bits do not match the accumulated parent values")
        merged["edited_bits"][offsets] = records["edited_bits"]
    keep = merged["base_bits"] != merged["edited_bits"]
    return merged[keep], int(accumulated.size + incoming.size - positions.size), int(np.count_nonzero(~keep))


def hash_compose(base, tensors, versions):
    """Hash the original and each exact virtual version in one source read."""
    original_hash = hashlib.sha256()
    version_hashes = [hashlib.sha256() for _ in versions]
    outside_hash = hashlib.sha256()
    outside_bytes = 0
    spans = []
    cursor = 0
    for name in tensors:
        tensor = base.tensors[name]
        spans.extend(((cursor, tensor.start, False), (tensor.start, tensor.end, True)))
        cursor = tensor.end
    spans.append((cursor, base.size, False))
    with base.model.open("rb") as source:
        for start, end, targeted in spans:
            if not targeted:
                outside_bytes += end - start
            for offset in range(start, end, weights.READ_BLOCK):
                raw = weights.read_exact(source, min(weights.READ_BLOCK, end - offset))
                original_hash.update(raw)
                if not targeted:
                    outside_hash.update(raw)
                    for digest in version_hashes:
                        digest.update(raw)
                    continue
                first = (offset - base.data_start) // 4
                for digest, records in zip(version_hashes, versions):
                    positions = records["position"]
                    lo, hi = np.searchsorted(positions, [first, first + len(raw) // 4])
                    block = raw
                    if hi > lo:
                        block = bytearray(raw)
                        indices = (positions[lo:hi] - first).astype(np.intp)
                        np.frombuffer(block, dtype="<u4")[indices] = records["edited_bits"][lo:hi]
                    digest.update(block)
    hashes = [original_hash.hexdigest(), *(digest.hexdigest() for digest in version_hashes)]
    return hashes, {"unchanged_bytes_outside_target_tensors": outside_bytes,
                    "outside_target_tensors_sha256": outside_hash.hexdigest()}


def compose(args):
    if len(args.patch) < 2:
        raise ValueError("Provide at least two ordered patches")
    output = archive_output(args.output)
    base = weights.checkpoint(args.base_dir)
    snapshots = {base.model: base.identity}
    actual_configs = {}
    for name in weights.CONFIGS:
        path = base.directory / name
        snapshots[path] = weights.stamp(path)
        actual_configs[name] = weights.file_info(path)

    original = (np.memmap(base.model, mode="r", dtype="<u4", offset=base.data_start)
                if base.size > base.data_start else np.empty(0, dtype="<u4"))
    accumulated = np.empty(0, dtype=CHANGE_DTYPE)
    versions, ancestry, expected_hashes = [], [], []
    target_names = set()
    expected_input_files = None
    root_files = None
    for path in args.patch:
        path = path.resolve(strict=True)
        snapshots.setdefault(path, weights.stamp(path))
        patch_info = weights.file_info(path)
        with ZipFile(path) as archive:
            metadata, receipt = read_metadata(archive, base)
            tensors, total = targeted_tensors(base, receipt)
            if metadata["change_count"] != total:
                raise ValueError(f"Patch metadata count differs from the edit receipt: {path}")
            inputs, outputs = model_files(receipt, "base"), model_files(receipt, "output")
            if expected_input_files is None:
                root_files = inputs
                expected_input_files = inputs
                expected_hashes.append(inputs[weights.MODEL]["sha256"])
            if inputs != expected_input_files:
                raise ValueError(f"Patch is not a direct child of the preceding checkpoint: {path}")
            for files in (inputs, outputs):
                if (files[weights.MODEL]["bytes"] != base.size
                        or any(files[name] != info for name, info in actual_configs.items())):
                    raise ValueError(f"Patch changes the original file layout or configuration: {path}")
            blocks = list(change_blocks(archive, base, tensors, total))
            incoming = np.concatenate(blocks) if blocks else np.empty(0, dtype=CHANGE_DTYPE)
            accumulated, overlaps, canceled = merge_changes(original, accumulated, incoming)
            versions.append(accumulated)
            target_names.update(tensors)
            expected_hashes.append(outputs[weights.MODEL]["sha256"])
            expected_input_files = outputs
            step = {"base_sha256": inputs[weights.MODEL]["sha256"],
                    "edited_sha256": outputs[weights.MODEL]["sha256"],
                    "patch_sha256": patch_info["sha256"],
                    "edit_receipt_sha256": metadata["source_edit_receipt_sha256"],
                    "plan_sha256": receipt.get("plan_sha256"),
                    "plan_description": receipt["plan"].get("description"),
                    "changed_words": total, "overlap_with_prefix": overlaps,
                    "returned_to_original_words": canceled}
            if "lineage" in receipt:
                step["lineage"] = receipt["lineage"]
            ancestry.append(step)

    tensors = sorted(target_names, key=lambda name: (base.tensors[name].start, base.tensors[name].end))
    print("Checking full original and intermediate checkpoint hashes", file=sys.stderr, flush=True)
    hashes, byte_audit = hash_compose(base, tensors, versions)
    for index, (actual, expected) in enumerate(zip(hashes, expected_hashes)):
        if actual != expected:
            raise ValueError(f"Full checksum mismatch at chain version {index}: expected {expected}, got {actual}")

    positions = accumulated["position"]
    values = accumulated["edited_bits"].view("<f4")
    materializer_edits = sparse_edits(base, tensors, positions, values)
    if not materializer_edits:
        materializer_edits = [{"tensor": tensors[0], "op": "scale", "factor": 1.0}]
    plan = {"version": 1, "base_sha256": hashes[0], "edits": materializer_edits,
            "description": "Replay the exact final values of the ordered checkpoint updates recorded in lineage."}
    operations = {}
    for name in tensors:
        first, lo, hi = target_span(base, base.tensors[name], positions)
        operations[name] = [{"op": "sparse_set", "positions": (positions[lo:hi] - first).astype(np.int64),
                             "values": values[lo:hi]}]
    reports = weights.measure_tensors(base, operations)
    totals = weights.aggregate_measurements(reports)
    if totals["fp32"]["changed_bit_patterns"] != accumulated.size:
        raise ValueError("Measured final F32 changes differ from the composed patch")
    lineage = {"version": 1, "root_model_sha256": hashes[0], "parent_model_sha256": hashes[-2], "inputs": ancestry}
    receipt = {
        "version": 1, "command": "apply", "plan": plan,
        "plan_sha256": hashlib.sha256(weights.encode_json(plan).encode("utf-8")).hexdigest(),
        "base": {**weights.model_descriptor(base), "files": root_files},
        "output": {"checkpoint_dir": receipt["output"]["checkpoint_dir"], "files": expected_input_files},
        "rollback": {"checkpoint_dir": str(base.directory), "model_sha256": hashes[0]},
        "byte_audit": byte_audit, "tensor_diffs": reports, "totals": totals, "lineage": lineage,
        "bf16_rounding": "round-to-nearest-even before subtracting widened weights", "numpy_version": np.__version__,
    }
    metadata = {"format": FORMAT, "data_start": base.data_start,
                "header_with_length_sha256": base.header_sha256, "change_count": int(accumulated.size),
                "source_edit_receipt_sha256": hashlib.sha256(weights.encode_json(receipt).encode("utf-8")).hexdigest(),
                "edit_receipt": receipt}
    blocks = (accumulated[offset : offset + weights.FLOAT_BLOCK]
              for offset in range(0, accumulated.size, weights.FLOAT_BLOCK))
    info = write_archive(output, metadata, blocks, snapshots)
    return {"patch": str(output), "patch_sha256": info["sha256"], "patch_bytes": info["bytes"],
            "changed_words": int(accumulated.size), "base_sha256": hashes[0], "parent_sha256": hashes[-2],
            "edited_sha256": hashes[-1], "lineage": lineage}


def control_support(base, archive, receipt, tensors, total):
    if total == 0:
        raise ValueError("The patch has no F32 changes for a direction control")
    records = np.concatenate(list(change_blocks(archive, base, tensors, total)))
    positions = records["position"]
    original = np.memmap(base.model, mode="r", dtype="<u4", offset=base.data_start)
    for name in tensors:
        tensor = base.tensors[name]
        first, lo, hi = target_span(base, tensor, positions)
        local = records[lo:hi]
        local_positions = local["position"] - first
        digest = hashlib.sha256()
        for offset in range(0, tensor.elements, weights.FLOAT_BLOCK):
            stop = min(offset + weights.FLOAT_BLOCK, tensor.elements)
            block = original[first + offset : first + stop].copy()
            start_idx, end_idx = np.searchsorted(local_positions, [offset, stop])
            indices = (local_positions[start_idx:end_idx] - offset).astype(np.intp)
            changed = local[start_idx:end_idx]
            if not np.array_equal(block[indices], changed["base_bits"]):
                raise ValueError(f"Patch input bits differ from the pinned base at {name}")
            block[indices] = changed["edited_bits"]
            digest.update(block)
        report = receipt["tensor_diffs"][name]
        if hi - lo != report["fp32"]["changed_bit_patterns"] or digest.hexdigest() != report["edited_sha256"]:
            raise ValueError(f"Patch tensor differs from the audited edit at {name}")
    before, after = records["base_bits"].view("<f4"), records["edited_bits"].view("<f4")
    active = before != after
    if not active.any():
        raise ValueError("The patch has no numerically changed F32 coordinates for a direction control")
    count = int(np.count_nonzero(active))
    if count != receipt["totals"]["fp32"]["changed_values"]:
        raise ValueError("Numerical F32 support differs from the audited edit")
    old = before[active]
    delta = after[active].astype(np.float64) - old.astype(np.float64)
    norm = math.sqrt(weights.squared_norm(delta))
    if not math.isclose(norm, receipt["totals"]["fp32"]["delta_l2"], rel_tol=1e-12):
        raise ValueError("Numerical F32 delta norm differs from the audited edit")
    return positions[active], old, delta, norm


def match_f32_direction(old, signs, target):
    base_values = old.astype(np.float64)
    amplitude = target / math.sqrt(old.size)
    tolerance = target * CONTROL_NORM_RTOL
    with np.errstate(over="ignore", under="ignore"):
        neighbors = np.nextafter(old, np.copysign(np.float32(np.inf), signs).astype(np.float32))

        def rounded(magnitude):
            trial = (base_values + signs * magnitude).astype("<f4")
            unchanged = trial == old
            trial[unchanged] = neighbors[unchanged]
            delta = trial.astype(np.float64) - base_values
            norm = math.sqrt(weights.squared_norm(delta))
            return trial, delta, norm

        trial, delta, norm = rounded(amplitude)
        if abs(norm - target) <= tolerance:
            return trial, delta, norm, amplitude
        # Search the common amplitude with the directions and support frozen.
        # A one-ULP step maintains support where rounding erases a requested step.
        lo, hi = 0.0, 2.0 * amplitude
        closest = norm
        for _ in range(64):
            magnitude = (lo + hi) * 0.5
            trial, delta, norm = rounded(magnitude)
            if abs(norm - target) < abs(closest - target):
                closest = norm
            if abs(norm - target) <= tolerance:
                return trial, delta, norm, magnitude
            if norm < target:
                lo = magnitude
            else:
                hi = magnitude
    raise ValueError(f"The seeded F32 direction misses the {CONTROL_NORM_RTOL:g} relative norm tolerance "
                     f"at this support. Target {target:.9g}, closest tried {closest:.9g}.")


def reflect_f32_direction(old, original_delta, target_norm):
    base_values = old.astype(np.float64)
    ideal = base_values - original_delta
    with np.errstate(over="ignore", under="ignore"):
        values = ideal.astype("<f4")
        unchanged = values == old
        # At a spacing boundary, a round-to-even tie can erase the reverse step.
        toward = np.copysign(np.float32(np.inf), -original_delta[unchanged]).astype(np.float32)
        values[unchanged] = np.nextafter(old[unchanged], toward)
    if not np.isfinite(values).all():
        raise ValueError("Reflected endpoints exceed the finite FP32 range")
    actual_delta = values.astype(np.float64) - base_values
    if np.any(actual_delta == 0) or np.any(np.signbit(actual_delta) == np.signbit(original_delta)):
        raise ValueError("Reflected FP32 values do not preserve the exact reversed numerical support")
    residual = actual_delta + original_delta
    residual_norm = math.sqrt(weights.squared_norm(residual))
    relative_residual = residual_norm / target_norm
    if relative_residual > CONTROL_NORM_RTOL:
        raise ValueError(f"FP32 reflection residual {relative_residual:.9g} exceeds relative tolerance "
                         f"{CONTROL_NORM_RTOL:g} at the original support")
    rounding = {
        "fp32_rounded_coordinates": int(np.count_nonzero(values.astype(np.float64) != ideal)),
        "fp32_support_preserving_nextafter": int(np.count_nonzero(unchanged)),
        "fp32_reflection_residual_l2": residual_norm,
        "relative_fp32_reflection_residual": relative_residual,
        "max_abs_fp32_reflection_residual": float(np.max(np.abs(residual))),
        "fp32_reflection_rtol": CONTROL_NORM_RTOL,
    }
    return values, actual_delta, math.sqrt(weights.squared_norm(actual_delta)), rounding


def control_plan(args):
    random_direction = args.command == "random-plan"
    if random_direction and args.seed < 0:
        raise ValueError("Seed must be a nonnegative integer")
    if os.path.lexists(args.output):
        raise ValueError(f"Output already exists: {args.output}")
    base = weights.checkpoint(args.base_dir)
    patch = args.patch.resolve(strict=True)
    patch_identity = weights.stamp(patch)
    patch_info = weights.file_info(patch)
    with ZipFile(patch) as archive:
        metadata, receipt = read_metadata(archive, base)
        tensors, total = targeted_tensors(base, receipt)
        if metadata["change_count"] != total:
            raise ValueError("Patch metadata count differs from the edit receipt")
        input_files = model_files(receipt, "base")
        configs = {base.directory / name: weights.stamp(base.directory / name) for name in weights.CONFIGS}
        for path in configs:
            if weights.file_info(path) != input_files[path.name]:
                raise ValueError(f"Input checkpoint configuration differs from the pinned base at {path.name}")
        print("Verifying the full pinned base before constructing the direction control", file=sys.stderr, flush=True)
        if weights.file_info(base.model) != input_files[weights.MODEL]:
            raise ValueError("Input model differs from the pinned base SHA-256")
        positions, old, original_delta, target_norm = control_support(base, archive, receipt, tensors, total)

    if random_direction:
        rng = np.random.Generator(np.random.PCG64(args.seed))
        signs = rng.integers(0, 2, size=old.size, dtype=np.int8) * 2 - 1
        values, actual_delta, actual_norm, amplitude = match_f32_direction(old, signs, target_norm)
        control = {"generator": CONTROL_METHOD, "seed": args.seed, "common_amplitude": amplitude}
        direction = (f"PCG64 seed {args.seed}, independent random signs on its numerical FP32 support "
                     "and matched FP32 delta L2.")
    else:
        values, actual_delta, actual_norm, rounding = reflect_f32_direction(old, original_delta, target_norm)
        control = {"generator": SIGN_METHOD, **rounding}
        direction = "Reflected FP32 endpoints around the original weights on the same numerical support."
    source_model = model_files(receipt, "output")[weights.MODEL]["sha256"]
    plan = {
        "version": 1, "base_sha256": input_files[weights.MODEL]["sha256"],
        "description": (f"Optional direction control for edit {source_model}. {direction} "
                        f"Reference patch SHA-256 {patch_info['sha256']}."),
        "edits": sparse_edits(base, tensors, positions, values),
    }
    weights.require_same_file(base.model, base.identity)
    weights.require_same_file(patch, patch_identity)
    for path, identity in configs.items():
        weights.require_same_file(path, identity)
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".wsp-control-", dir=output.parent) as temp:
        stage = Path(temp) / "plan.json"
        raw = (json.dumps(plan, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n").encode("utf-8")
        stage.write_bytes(raw)
        publish_file(stage, output)
    cosine = float(np.einsum("i,i->", original_delta, actual_delta)) / (target_norm * actual_norm)
    return {"plan": str(output), "plan_sha256": hashlib.sha256(raw).hexdigest(),
            "plan_version": 1, **control,
            "base_sha256": plan["base_sha256"], "source_edit_sha256": source_model,
            "source_patch_sha256": patch_info["sha256"], "fp32_support": int(old.size),
            "ignored_zero_sign_word_changes": total - int(old.size), "source_fp32_delta_l2": target_norm,
            "control_fp32_delta_l2": actual_norm, "fp32_norm_rtol": CONTROL_NORM_RTOL,
            "relative_fp32_norm_error": abs(actual_norm - target_norm) / target_norm,
            "cosine_to_source_edit_fp32": min(1.0, max(-1.0, cosine)),
            "bf16_measurement": "run weight_edit.py preview"}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subcommands = parser.add_subparsers(dest="command", required=True)
    package = subcommands.add_parser("pack", help="package changes in a verified edited checkpoint")
    package.add_argument("--base-dir", type=Path, required=True)
    package.add_argument("--candidate-dir", type=Path, required=True)
    package.add_argument("--output", type=Path, required=True)
    unpack = subcommands.add_parser("restore", help="reconstruct the exact checkpoint and verify the output")
    unpack.add_argument("--base-dir", type=Path, required=True, help="input checkpoint directory")
    unpack.add_argument("--patch", type=Path, required=True)
    unpack.add_argument("--output-dir", type=Path, required=True)
    unpack.add_argument("--reverse", action="store_true", help="use the edited checkpoint as input and recover the base")
    composition = subcommands.add_parser("compose", help="combine ordered versioned patches relative to the original")
    composition.add_argument("--base-dir", type=Path, required=True, help="immutable original checkpoint directory")
    composition.add_argument("--patch", type=Path, action="append", required=True, help="ordered input patch, repeatable")
    composition.add_argument("--output", type=Path, required=True)
    control_modes = (("random-plan", "make a support- and norm-matched random FP32 direction control"),
                     ("sign-plan", "reflect the edited FP32 endpoints around the original checkpoint"))
    for name, help_text in control_modes:
        control = subcommands.add_parser(name, help=help_text)
        control.add_argument("--base-dir", type=Path, required=True)
        control.add_argument("--patch", type=Path, required=True)
        control.add_argument("--output", type=Path, required=True)
        if name == "random-plan":
            control.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    if np is None:
        parser.error("NumPy is required. The Phase 1 policy environment provides it.")
    try:
        commands = {"pack": pack, "restore": restore, "compose": compose,
                    "random-plan": control_plan, "sign-plan": control_plan}
        result = commands[args.command](args)
        sys.stdout.write(weights.encode_json(result))
    except (BadZipFile, EOFError, KeyError, OSError, OverflowError, TypeError, ValueError) as error:
        parser.exit(1, f"weight_delta: {error}\n")


if __name__ == "__main__":
    main()
