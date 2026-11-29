#!/usr/bin/env python3
"""Inspect and edit the F32 LingBot WSP checkpoint on CPU.

Plans are JSON objects with base_sha256, edits, and optional version (1) and
description. Each edit names a tensor and an op, with optional reason text.
Operations run in list order, and all indices are zero-based.

    scale         factor: 0.95
    row_scale     rows: {"14": 1.1, "15": 1.05}
    sparse_add    entries: [{"index": [14, 0], "value": 0.01}]
    sparse_set    entries: [{"index": [14, 0], "value": 0.01}]
    add           delta: "delta.npy", scale: 1.0
    low_rank_add  left: "left.npy", right: "right.npy", scale: 1.0

Array operands can be inline or paths to C-order .npy files, relative to the
plan. Dense deltas have the target shape. Low-rank operands use [m, r] and
[r, n] for a matrix of shape [m, n]. Scale defaults to 1.0 for add operations.
Arithmetic uses float32 and receipt norms accumulate actual deltas in float64.
"""

from __future__ import annotations

import argparse
from bisect import bisect_left
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory

try:
    import numpy as np
except ModuleNotFoundError as error:
    if error.name != "numpy":
        raise
    np = None


MODEL = "model.safetensors"
CONFIGS = ("config.json", "lingbotvla_cli.yaml")
RECEIPT = "weight_edit_receipt.json"
F32 = "<f4"
READ_BLOCK = 8 * 1024 * 1024
FLOAT_BLOCK = 512 * 1024
MAX_INSPECT_VALUES = 65_536
OP_FIELDS = {
    "scale": ({"factor"}, set()),
    "row_scale": ({"rows"}, set()),
    "sparse_add": ({"entries"}, set()),
    "sparse_set": ({"entries"}, set()),
    "add": ({"delta"}, {"scale"}),
    "low_rank_add": ({"left", "right"}, {"scale"}),
}


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key {key!r}")
        result[key] = value
    return result


def reject_constant(token):
    raise ValueError(f"Invalid JSON number {token}")


def load_json(raw):
    return json.loads(raw, object_pairs_hook=unique_keys, parse_constant=reject_constant)


def encode_json(value):
    return json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def stamp(path):
    info = path.stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def require_same_file(path, original):
    if stamp(path) != original:
        raise ValueError(f"File changed during the operation: {path}")


def file_info(path):
    original = stamp(path)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(READ_BLOCK), b""):
            digest.update(block)
    require_same_file(path, original)
    return {"bytes": original[2], "sha256": digest.hexdigest()}


def read_exact(handle, size):
    data = handle.read(size)
    if len(data) != size:
        raise ValueError(f"Unexpected end of file in {handle.name}")
    return data


@dataclass(frozen=True)
class Tensor:
    shape: tuple[int, ...]
    start: int
    end: int

    @property
    def elements(self):
        return (self.end - self.start) // 4

    def describe(self, data_start):
        return {
            "dtype": "F32",
            "shape": list(self.shape),
            "elements": self.elements,
            "data_offsets": [self.start - data_start, self.end - data_start],
            "file_byte_offsets": [self.start, self.end],
        }


@dataclass(frozen=True)
class Checkpoint:
    directory: Path
    model: Path
    identity: tuple[int, ...]
    data_start: int
    header_sha256: str
    metadata: dict
    tensors: dict[str, Tensor]

    @property
    def size(self):
        return self.identity[2]


def checkpoint(directory):
    directory = directory.resolve()
    model = directory / MODEL
    if not model.is_file():
        raise ValueError(f"Single-file checkpoint required at {model}")
    identity = stamp(model)
    with model.open("rb") as handle:
        prefix = read_exact(handle, 8)
        size = int.from_bytes(prefix, "little")
        if not 2 <= size <= min(100_000_000, identity[2] - 8):
            raise ValueError(f"Invalid safetensors header length in {model}: {size}")
        header = read_exact(handle, size)
    data_start = 8 + size
    document = load_json(header)
    if not isinstance(document, dict):
        raise ValueError("Safetensors header must be a JSON object")
    metadata = document.pop("__metadata__", {})
    if not isinstance(metadata, dict) or any(not isinstance(v, str) for v in metadata.values()):
        raise ValueError("Safetensors metadata values must be strings")
    tensors = {}
    for name, entry in document.items():
        if not isinstance(entry, dict) or entry.get("dtype") != "F32":
            raise ValueError(f"Expected an F32 tensor at {name}")
        shape, offsets = entry.get("shape"), entry.get("data_offsets")
        if not isinstance(shape, list) or any(type(dim) is not int or dim < 0 for dim in shape):
            raise ValueError(f"Invalid shape for {name}")
        if (not isinstance(offsets, list) or len(offsets) != 2
                or any(type(offset) is not int or offset < 0 for offset in offsets)
                or offsets[1] - offsets[0] != 4 * math.prod(shape)):
            raise ValueError(f"Invalid data offsets for {name}")
        tensors[name] = Tensor(tuple(shape), data_start + offsets[0], data_start + offsets[1])
    cursor = data_start
    for tensor in sorted(tensors.values(), key=lambda item: (item.start, item.end)):
        if tensor.start != cursor:
            raise ValueError("Safetensors payload contains a gap or overlapping tensors")
        cursor = tensor.end
    if cursor != identity[2]:
        raise ValueError("Safetensors payload length differs from the file length")
    require_same_file(model, identity)
    return Checkpoint(directory, model, identity, data_start,
                      hashlib.sha256(prefix + header).hexdigest(), metadata, tensors)


def real_f32(value, label):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number")
    with np.errstate(over="ignore"):
        number = np.float32(value)
    if not np.isfinite(number):
        raise ValueError(f"{label} is outside the float32 range")
    return number


def flat_index(index, shape):
    if (not isinstance(index, list) or len(index) != len(shape)
            or any(type(value) is not int or not 0 <= value < dim
                   for value, dim in zip(index, shape))):
        raise ValueError(f"Index {index!r} is outside shape {shape}")
    offset = 0
    for value, dim in zip(index, shape):
        offset = offset * dim + value
    return offset


def plan_array(value, plan_dir, assets):
    if isinstance(value, str):
        path = (plan_dir / value).resolve()
        if path.suffix != ".npy":
            raise ValueError(f"Array operands must use .npy files: {path}")
        if path not in assets:
            identity = stamp(path)
            info = file_info(path)
            array = np.load(path, mmap_mode="r", allow_pickle=False)
            require_same_file(path, identity)
            assets[path] = (array, identity, info)
        array = assets[path][0]
    else:
        array = np.asarray(value)
    if not isinstance(array, np.ndarray) or array.dtype.kind not in "fiu" or not array.flags.c_contiguous:
        raise ValueError("Array operands must contain real numbers in C order")
    return array


def load_plan(path, base):
    raw = path.read_bytes()
    document = load_json(raw)
    if (not isinstance(document, dict)
            or set(document) - {"version", "description", "base_sha256", "edits"}
            or type(document.get("version", 1)) is not int or document.get("version", 1) != 1):
        raise ValueError("Expected a version 1 plan with base_sha256, edits and optional description")
    expected = document.get("base_sha256")
    if not isinstance(expected, str) or not re.fullmatch(r"[a-fA-F0-9]{64}", expected):
        raise ValueError("Plan base_sha256 must be the expected 64-character checkpoint SHA-256")
    if not isinstance(document.get("description", ""), str):
        raise ValueError("Plan description must be text")
    if not isinstance(document.get("edits"), list) or not document["edits"]:
        raise ValueError("Plan needs at least one edit")
    edits, assets = {}, {}
    for spec in document["edits"]:
        if not isinstance(spec, dict):
            raise ValueError("Each edit must be a JSON object")
        name, op = spec.get("tensor"), spec.get("op")
        if not isinstance(name, str) or name not in base.tensors:
            raise ValueError(f"Unknown tensor {name!r}")
        if not isinstance(op, str) or op not in OP_FIELDS:
            raise ValueError(f"Unknown edit operation {op!r} for {name}")
        required, optional = OP_FIELDS[op]
        if required - spec.keys() or spec.keys() - (required | optional | {"tensor", "op", "reason"}):
            raise ValueError(f"Wrong fields for {op} on {name}")
        if not isinstance(spec.get("reason", ""), str):
            raise ValueError(f"Edit reason for {name} must be text")
        shape = base.tensors[name].shape
        prepared = {"op": op}
        if op == "scale":
            prepared["factor"] = real_f32(spec["factor"], "scale factor")
        elif op == "row_scale":
            rows = spec["rows"]
            if not shape or not isinstance(rows, dict) or not rows:
                raise ValueError(f"Expected a nonempty row-to-factor mapping for {name}")
            mapped = []
            for key, factor in rows.items():
                if not re.fullmatch(r"0|[1-9][0-9]*", key) or int(key) >= shape[0]:
                    raise ValueError(f"Invalid row {key!r} for {name}")
                mapped.append((int(key), real_f32(factor, f"row {key} factor")))
            prepared["rows"] = sorted(mapped)
        elif op in {"sparse_add", "sparse_set"}:
            points = spec["entries"]
            if not isinstance(points, list) or not points:
                raise ValueError(f"Expected nonempty indexed entries for {name}")
            indexed = {}
            for point in points:
                if not isinstance(point, dict) or set(point) != {"index", "value"}:
                    raise ValueError(f"Each sparse entry for {name} needs index and value")
                position = flat_index(point["index"], shape)
                if position in indexed:
                    raise ValueError(f"Duplicate sparse index for {name}: {point['index']}")
                indexed[position] = real_f32(point["value"], "sparse value")
            ordered = sorted(indexed)
            prepared["positions"] = np.asarray(ordered, dtype=np.int64)
            prepared["values"] = np.asarray([indexed[index] for index in ordered], dtype=F32)
        elif op == "add":
            delta = plan_array(spec["delta"], path.parent, assets)
            if delta.shape != shape:
                raise ValueError(f"Dense delta for {name} needs shape {shape}, got {delta.shape}")
            prepared["delta"] = delta.reshape(-1)
            prepared["factor"] = real_f32(spec.get("scale", 1), "delta scale")
        else:
            left = plan_array(spec["left"], path.parent, assets)
            right = plan_array(spec["right"], path.parent, assets)
            if (len(shape) != 2 or left.ndim != 2 or right.ndim != 2 or left.shape[1] == 0
                    or left.shape != (shape[0], right.shape[0]) or right.shape[1] != shape[1]):
                raise ValueError(f"Low-rank factors for {name} need shapes [m, r] and [r, n] for {shape}")
            prepared.update(left=left, right=right, factor=real_f32(spec.get("scale", 1), "delta scale"))
        edits.setdefault(name, []).append(prepared)
    return document, hashlib.sha256(raw).hexdigest(), edits, assets


def apply_block(values, start, row_width, edits):
    stop = start + values.size
    for edit in edits:
        op = edit["op"]
        if op == "scale":
            values *= edit["factor"]
        elif op == "row_scale":
            rows = edit["rows"]
            begin = bisect_left(rows, (start // row_width,))
            end = bisect_left(rows, ((stop - 1) // row_width + 1,))
            for row, factor in rows[begin:end]:
                lo = max(start, row * row_width) - start
                hi = min(stop, (row + 1) * row_width) - start
                values[lo:hi] *= factor
        elif op in {"sparse_add", "sparse_set"}:
            positions = edit["positions"]
            lo, hi = np.searchsorted(positions, [start, stop])
            local = positions[lo:hi] - start
            if op == "sparse_add":
                values[local] += edit["values"][lo:hi]
            else:
                values[local] = edit["values"][lo:hi]
        elif op == "add":
            values += edit["delta"][start:stop].astype(F32, copy=False) * edit["factor"]
        else:
            left = edit["left"][start // row_width : stop // row_width]
            delta = np.matmul(left, edit["right"], dtype=np.float32)
            values += delta.reshape(-1) * edit["factor"]


def bf16_values(values):
    """Round finite F32 values to BF16, then widen exactly for delta metrics."""
    bits = values.view("<u4")
    rounded = bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)
    rounded &= np.uint32(0xFFFF0000)
    return rounded.view(F32)


def squared_norm(values):
    return float(np.einsum("i,i->", values, values))


@dataclass
class Difference:
    base_sq: float = 0.0
    edited_sq: float = 0.0
    delta_sq: float = 0.0
    max_delta: float = 0.0
    changed_values: int = 0
    changed_bit_patterns: int = 0
    base_nonfinite: int = 0
    edited_nonfinite: int = 0

    def update(self, before, after):
        changed = before.view("<u4") != after.view("<u4")
        self.changed_bit_patterns += int(np.count_nonzero(changed))
        self.changed_values += int(np.count_nonzero(before != after))
        old = before.astype(np.float64)
        new = after.astype(np.float64)
        self.base_nonfinite += int(np.count_nonzero(~np.isfinite(old)))
        self.edited_nonfinite += int(np.count_nonzero(~np.isfinite(new)))
        if not self.base_nonfinite:
            self.base_sq += squared_norm(old)
        if not self.edited_nonfinite:
            self.edited_sq += squared_norm(new)
        if not (self.base_nonfinite or self.edited_nonfinite):
            delta = new - old
            self.delta_sq += squared_norm(delta)
            self.max_delta = max(self.max_delta, float(np.max(np.abs(delta), initial=0)))
        return changed

    def describe(self):
        base = None if self.base_nonfinite else math.sqrt(self.base_sq)
        valid_delta = not (self.base_nonfinite or self.edited_nonfinite)
        delta = math.sqrt(self.delta_sq) if valid_delta else None
        return {
            "base_l2": base,
            "edited_l2": None if self.edited_nonfinite else math.sqrt(self.edited_sq),
            "delta_l2": delta,
            "relative_delta_l2": delta / base if valid_delta and base else None,
            "max_abs_delta": self.max_delta if valid_delta else None,
            "changed_values": self.changed_values,
            "changed_bit_patterns": self.changed_bit_patterns,
            "base_nonfinite": self.base_nonfinite,
            "edited_nonfinite": self.edited_nonfinite,
        }


def measure_tensors(base, edits, writer=None):
    reports = {}
    with base.model.open("rb") as source, np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for name, operations in edits.items():
            tensor = base.tensors[name]
            fp32, bf16 = Difference(), Difference()
            before_hash, after_hash = hashlib.sha256(), hashlib.sha256()
            different_bytes = 0
            width = math.prod(tensor.shape[1:])
            # Only the matrix product needs row-aligned blocks.
            block_size = FLOAT_BLOCK
            if width and any(edit["op"] == "low_rank_add" for edit in operations):
                block_size = max(1, FLOAT_BLOCK // width) * width
            source.seek(tensor.start)
            for start in range(0, tensor.elements, block_size):
                count = min(block_size, tensor.elements - start)
                raw = read_exact(source, 4 * count)
                old = np.frombuffer(raw, dtype=F32)
                new = old.copy()
                apply_block(new, start, width, operations)
                if not np.isfinite(old).all() or not np.isfinite(new).all():
                    raise ValueError(f"Non-finite F32 values in edit for {name}")
                before_hash.update(raw)
                after_hash.update(new)
                changed = fp32.update(old, new)
                bf16.update(bf16_values(old), bf16_values(new))
                if changed.any():
                    different_bytes += int(np.count_nonzero(old.view("u1") != new.view("u1")))
                    if writer is not None:
                        first = int(changed.argmax())
                        last = count - int(changed[::-1].argmax())
                        writer.seek(tensor.start + 4 * (start + first))
                        writer.write(new[first:last])
            reports[name] = {
                **tensor.describe(base.data_start),
                "base_sha256": before_hash.hexdigest(),
                "edited_sha256": after_hash.hexdigest(),
                "changed_storage_bytes": different_bytes,
                "fp32": fp32.describe(),
                "bf16": bf16.describe(),
            }
    require_same_file(base.model, base.identity)
    return reports


def clone_or_copy(source, target):
    if sys.platform == "linux":
        import fcntl

        with source.open("rb") as src, target.open("xb") as dst:
            try:
                fcntl.ioctl(dst.fileno(), 0x40049409, src.fileno())  # Linux FICLONE
            except OSError:
                pass
            else:
                return "linux_reflink"
    elif sys.platform == "darwin":
        copy = subprocess.run(["/bin/cp", "-c", str(source), str(target)], capture_output=True)
        if copy.returncode == 0:
            return "macos_clone_or_copy"
    shutil.copyfile(source, target)
    return "file_copy"


def audit(base, candidate, reports):
    if not reports or set(reports) - base.tensors.keys():
        raise ValueError("Receipt needs a valid set of targeted tensors")
    if candidate.samefile(base.model):
        raise ValueError("Candidate and base must be separate files")
    candidate_identity = stamp(candidate)
    if candidate_identity[2] != base.size:
        raise ValueError("Candidate file size differs from the base")
    base_hash, candidate_hash, shared_hash = (hashlib.sha256() for _ in range(3))
    shared_bytes = 0
    with base.model.open("rb") as left, candidate.open("rb") as right:
        def scan(end, compare):
            left_hash, right_hash = hashlib.sha256(), hashlib.sha256()
            for offset in range(left.tell(), end, READ_BLOCK):
                length = min(READ_BLOCK, end - offset)
                old, new = read_exact(left, length), read_exact(right, length)
                base_hash.update(old)
                candidate_hash.update(new)
                if compare:
                    if old != new:
                        raise ValueError(f"Candidate changed outside target tensors near byte {offset}")
                    shared_hash.update(old)
                else:
                    left_hash.update(old)
                    right_hash.update(new)
            return left_hash.hexdigest(), right_hash.hexdigest()

        for name in sorted(reports, key=lambda key: (base.tensors[key].start, base.tensors[key].end)):
            tensor = base.tensors[name]
            shared_bytes += tensor.start - left.tell()
            scan(tensor.start, compare=True)
            before, after = scan(tensor.end, compare=False)
            if (before != reports[name]["base_sha256"] or after != reports[name]["edited_sha256"]
                    or [tensor.start, tensor.end] != reports[name]["file_byte_offsets"]):
                raise ValueError(f"Readback differs from the expected tensor bytes for {name}")
        shared_bytes += base.size - left.tell()
        scan(base.size, compare=True)
    require_same_file(base.model, base.identity)
    require_same_file(candidate, candidate_identity)
    return {
        "base_model": {"bytes": base.size, "sha256": base_hash.hexdigest()},
        "edited_model": {"bytes": base.size, "sha256": candidate_hash.hexdigest()},
        "unchanged_bytes_outside_target_tensors": shared_bytes,
        "outside_target_tensors_sha256": shared_hash.hexdigest(),
    }


def aggregate_measurements(reports):
    result = {"changed_storage_bytes": sum(item["changed_storage_bytes"] for item in reports.values())}
    for dtype in ("fp32", "bf16"):
        items = [item[dtype] for item in reports.values()]
        total = {}
        for key in ("changed_values", "changed_bit_patterns", "base_nonfinite", "edited_nonfinite"):
            total[key] = sum(item[key] for item in items)
        for key in ("base_l2", "edited_l2", "delta_l2"):
            values = [item[key] for item in items]
            total[key] = None if None in values else math.hypot(*values)
        total["relative_delta_l2"] = (total["delta_l2"] / total["base_l2"]
                                     if total["delta_l2"] is not None and total["base_l2"] else None)
        maxima = [item["max_abs_delta"] for item in items]
        total["max_abs_delta"] = None if None in maxima else max(maxima)
        result[dtype] = total
    return result


def model_descriptor(base):
    return {
        "checkpoint_dir": str(base.directory),
        "header_bytes": base.data_start - 8,
        "header_with_length_sha256": base.header_sha256,
        "tensor_count": len(base.tensors),
        "elements": sum(tensor.elements for tensor in base.tensors.values()),
    }


def region_details(source, start, shape, stats, values):
    elements = math.prod(shape)
    report = {}
    if stats:
        source.seek(start)
        total = total_squares = 0.0
        finite_count = nonzero_count = 0
        minimum, maximum = math.inf, -math.inf
        for offset in range(0, elements, FLOAT_BLOCK):
            count = min(FLOAT_BLOCK, elements - offset)
            data = np.frombuffer(read_exact(source, count * 4), dtype=F32)
            finite = data[np.isfinite(data)].astype(np.float64)
            finite_count += len(finite)
            nonzero_count += int(np.count_nonzero(finite))
            total += float(finite.sum())
            total_squares += squared_norm(finite)
            minimum = min(minimum, float(finite.min(initial=math.inf)))
            maximum = max(maximum, float(finite.max(initial=-math.inf)))
        report["stats"] = {
            "elements": elements, "finite": finite_count, "nonfinite": elements - finite_count,
            "nonzero_finite": nonzero_count, "l2_finite": math.sqrt(total_squares),
            "mean_finite": total / finite_count if finite_count else None,
            "min_finite": minimum if finite_count else None,
            "max_finite": maximum if finite_count else None,
        }
    if values:
        source.seek(start)
        data = np.frombuffer(read_exact(source, elements * 4), dtype=F32)
        printable = data.astype(object)
        printable[~np.isfinite(data)] = None
        report["values"] = printable.reshape(shape).tolist()
    return report


def inspect(args):
    base = checkpoint(args.base_dir)
    names = list(dict.fromkeys(args.tensor)) if args.tensor else list(base.tensors)
    selected = {}
    rows = list(dict.fromkeys(args.rows or []))
    if (rows or args.values) and not args.tensor:
        raise ValueError("Specify --tensor when requesting rows or values")
    total_values = 0
    for name in names:
        if name not in base.tensors:
            raise ValueError(f"Unknown tensor {name!r}")
        tensor = base.tensors[name]
        if rows and (not tensor.shape or any(not 0 <= row < tensor.shape[0] for row in rows)):
            raise ValueError(f"Invalid row selection for {name} with shape {tensor.shape}")
        total_values += math.prod(tensor.shape[1:]) * len(rows) if rows else tensor.elements
    if args.values and total_values > MAX_INSPECT_VALUES:
        raise ValueError(f"--values allows up to {MAX_INSPECT_VALUES} elements. Select a smaller slice.")
    with base.model.open("rb") as source:
        for name in names:
            tensor = base.tensors[name]
            item = tensor.describe(base.data_start)
            if rows:
                row_shape = tensor.shape[1:]
                row_bytes = 4 * math.prod(row_shape)
                item["rows"] = {str(row): region_details(source, tensor.start + row * row_bytes,
                                                         row_shape, True, args.values) for row in rows}
            elif args.stats or args.values:
                item.update(region_details(source, tensor.start, tensor.shape, args.stats, args.values))
            selected[name] = item
    info = file_info(base.model) if args.sha256 else {"bytes": base.size}
    require_same_file(base.model, base.identity)
    return {**model_descriptor(base), "file": info, "metadata": base.metadata, "tensors": selected}


def publish(stage, output):
    # Reserve without overwriting a concurrent caller. The loader's weight file
    # appears only after the audited candidate's configuration and receipt.
    output.mkdir()
    published = []
    try:
        for name in (*CONFIGS, RECEIPT, MODEL):
            destination = output / name
            (stage / name).rename(destination)
            published.append(destination)
    except BaseException:
        for destination in reversed(published):
            destination.unlink()
        output.rmdir()
        raise


def edit_checkpoint(args):
    base = checkpoint(args.base_dir)
    plan_path = args.plan.resolve()
    plan, plan_hash, edits, assets = load_plan(plan_path, base)
    expected = plan["base_sha256"].lower()
    report = {
        "version": 1,
        "command": args.command,
        "base": model_descriptor(base),
        "plan": plan,
        "plan_sha256": plan_hash,
        "array_files": {str(path): asset[2] for path, asset in assets.items()},
        "numpy_version": np.__version__,
        "bf16_rounding": "round-to-nearest-even before subtracting widened weights",
    }
    if args.command == "preview":
        info = file_info(base.model)
        if info["sha256"] != expected:
            raise ValueError(f"Base SHA-256 mismatch: expected {expected}, got {info['sha256']}")
        reports = measure_tensors(base, edits)
        for path, (_, identity, _) in assets.items():
            require_same_file(path, identity)
        report["base"]["files"] = {MODEL: info}
        return {**report, "tensor_diffs": reports, "totals": aggregate_measurements(reports)}

    if os.path.lexists(args.output_dir):
        raise ValueError(f"Output already exists: {args.output_dir}")
    output = args.output_dir.resolve()
    if any(parent.is_dir() and parent.samefile(base.directory) for parent in output.parents):
        raise ValueError("Output must be outside the base checkpoint directory")
    configs = {name: file_info(base.directory / name) for name in CONFIGS}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".wsp-edit-", dir=output.parent) as temp:
        stage = Path(temp)
        print(f"Staging {base.size:,} bytes from {base.model}", file=sys.stderr, flush=True)
        staged_model = stage / MODEL
        report["copy_method"] = clone_or_copy(base.model, staged_model)
        if staged_model.samefile(base.model):
            raise ValueError("Staged model must have a separate inode from the base")
        staged_model.chmod(stat.S_IMODE(staged_model.stat().st_mode) | stat.S_IWUSR)
        with staged_model.open("r+b") as writer:
            reports = measure_tensors(base, edits, writer)
            writer.flush()
            os.fsync(writer.fileno())
        print("Checking the full base and edited files", file=sys.stderr, flush=True)
        checked = audit(base, staged_model, reports)
        if checked["base_model"]["sha256"] != expected:
            got = checked["base_model"]["sha256"]
            raise ValueError(f"Base SHA-256 mismatch: expected {expected}, got {got}")
        for name, info in configs.items():
            shutil.copyfile(base.directory / name, stage / name)
            if file_info(stage / name) != info or file_info(base.directory / name) != info:
                raise ValueError(f"Checkpoint configuration changed during copy: {name}")
        for path, (_, identity, _) in assets.items():
            require_same_file(path, identity)
        require_same_file(base.model, base.identity)
        report["base"]["files"] = {**configs, MODEL: checked.pop("base_model")}
        report["output"] = {"checkpoint_dir": str(output),
                            "files": {**configs, MODEL: checked.pop("edited_model")}}
        report["byte_audit"] = checked
        report["tensor_diffs"] = reports
        report["totals"] = aggregate_measurements(reports)
        report["rollback"] = {"checkpoint_dir": str(base.directory), "model_sha256": expected}
        (stage / RECEIPT).write_text(encode_json(report), encoding="utf-8")
        publish(stage, output)
    return report


def verify(args):
    output = args.output_dir.resolve()
    report = load_json((output / RECEIPT).read_bytes())
    if not isinstance(report, dict) or report.get("version") != 1 or report.get("command") != "apply":
        raise ValueError("Expected a version 1 apply receipt")
    base = checkpoint(args.base_dir or Path(report["base"]["checkpoint_dir"]))
    check = audit(base, output / MODEL, report["tensor_diffs"])
    base_model, edited_model = check.pop("base_model"), check.pop("edited_model")
    if (base_model != report["base"]["files"][MODEL] or edited_model != report["output"]["files"][MODEL]
            or base_model["sha256"] != report["plan"]["base_sha256"].lower()
            or check != report["byte_audit"]):
        raise ValueError("Checkpoint full-file audit differs from the receipt")
    for name in CONFIGS:
        if (file_info(base.directory / name) != report["base"]["files"][name]
                or file_info(output / name) != report["output"]["files"][name]
                or report["base"]["files"][name] != report["output"]["files"][name]):
            raise ValueError(f"Checkpoint configuration differs from the receipt: {name}")
    return {"verified": True, "edited_model": edited_model, "byte_audit": check,
            "checkpoint_dir": str(output), "rollback_checkpoint_dir": str(base.directory),
            "rollback_model": base_model}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    inventory = commands.add_parser("inspect", help="list tensor metadata or read selected F32 weights")
    inventory.add_argument("--base-dir", type=Path, required=True)
    inventory.add_argument("--tensor", action="append", default=[], help="exact tensor name, repeatable")
    inventory.add_argument("--stats", action="store_true", help="scan selected tensors for summary statistics")
    inventory.add_argument("--rows", nargs="+", type=int, help="summarize selected zero-based rows")
    inventory.add_argument("--values", action="store_true", help="include values from selected small slices")
    inventory.add_argument("--sha256", action="store_true", help="hash the complete base file")
    for name, help_text in (("preview", "measure the proposed edit without writing a candidate"),
                            ("apply", "materialize and audit a separate checkpoint")):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--base-dir", type=Path, required=True)
        command.add_argument("--plan", type=Path, required=True)
        if name == "apply":
            command.add_argument("--output-dir", type=Path, required=True)
    readback = commands.add_parser("verify", help="recheck candidate audit and resolve the rollback directory")
    readback.add_argument("--output-dir", type=Path, required=True)
    readback.add_argument("--base-dir", type=Path)
    args = parser.parse_args()
    needs_numpy = (args.command in {"preview", "apply"}
                   or (args.command == "inspect" and (args.stats or args.rows or args.values)))
    if needs_numpy and np is None:
        parser.error("NumPy is required for this command. The Phase 1 policy environment provides it.")
    try:
        if args.command == "inspect":
            report = inspect(args)
        elif args.command == "verify":
            report = verify(args)
        else:
            report = edit_checkpoint(args)
        sys.stdout.write(encode_json(report))
    except (KeyError, OSError, OverflowError, TypeError, ValueError) as error:
        parser.exit(1, f"weight_edit: {error}\n")


if __name__ == "__main__":
    main()
