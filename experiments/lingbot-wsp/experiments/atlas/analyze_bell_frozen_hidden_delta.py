#!/usr/bin/env python3
"""Measure the two edited MLP units on archived, unchanged original hidden inputs."""

import argparse
from contextlib import contextmanager
import hashlib
import io
import json
from pathlib import Path
import struct
import tarfile

import numpy as np

from summarize import read_object, require, write_report


ORIGINAL = "12153da33b2712d1e17a35a334596f205bb95b6dcd6ad8725ef5d27d6d968752"
CANDIDATE = "3486b93bac37a735ed809cd3632202a7318a48ff54166b11d1eaae0c6a6bbd5b"
UNITS = {"right": 1906, "left": 1648}
FEATURES = ("gate_proj", "up_proj", "down_proj")
HIDDEN = 768
EARLY = 6
OBSERVED_SCOPES = {"development capture", "observed development queries", "Probe original model late-phase trigger and protections"}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def bf16(value):
    """Round float32 to bfloat16, preserving its bit-exact float32 representation."""
    array = np.ascontiguousarray(value, dtype=np.float32)
    bits = array.view(np.uint32)
    return ((bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)) & np.uint32(0xFFFF0000)).view(np.float32)


def load_edit(path, tensor_proof):
    with tarfile.open(path, "r:gz") as bundle:
        plan_raw = bundle.extractfile("composition/edit_plan.json").read()
        patch_raw = bundle.extractfile("pilot/weights/candidate_delta.npz").read()
        receipt = json.load(bundle.extractfile("pilot/weights/candidate_receipt.json"))
    require(receipt["base_sha256"] == tensor_proof["base_sha256"] == ORIGINAL
            and receipt["edited_sha256"] == tensor_proof["edited_sha256"] == CANDIDATE
            and sha(plan_raw) == receipt["plan_sha256"] == tensor_proof["plan_sha256"]
            and sha(patch_raw) == receipt["patch_sha256"] == tensor_proof["patch_sha256"],
            "Patch, plan or staged checkpoint evidence differs")
    plan = json.loads(plan_raw)
    with np.load(io.BytesIO(patch_raw), allow_pickle=False) as patch:
        offsets, before, after = (patch[name].copy() for name in ("offsets", "before", "after"))
    require(len(offsets) == len(before) == len(after) == tensor_proof["exact_words_compared_each"] == 4608,
            "Wrong number of verified words")
    locations = {int(offset): index for index, offset in enumerate(offsets)}
    require(len(locations) == len(offsets), "Repeated checkpoint word offsets")
    coefficients = {unit: {field: np.empty((2, HIDDEN), dtype=np.float32) for field in FEATURES}
                    for unit in UNITS.values()}
    seen = set()
    for edit in plan["edits"]:
        name = edit["tensor"]
        tensor = tensor_proof["tensor_headers"][name]
        require(".layers.35.mlp." in name and tensor["dtype"] == "F32" and edit["op"] == "sparse_set",
                "Unexpected tensor in approved edit")
        field = name.split(".")[-2]
        for entry in edit["entries"]:
            row, col = entry["index"]
            unit, axis = (col, row) if field == "down_proj" else (row, col)
            address = tensor["absolute_start"] + 4 * (row * tensor["shape"][1] + col)
            index = locations[address]
            key = unit, field, axis
            require(key not in seen and 0 <= axis < HIDDEN and np.float32(entry["value"]) == after[index].view(np.float32),
                    "A named edit does not match the archived sparse word")
            coefficients[unit][field][:, axis] = before[index].view(np.float32), after[index].view(np.float32)
            seen.add(key)
    require(len(seen) == len(locations), "Unmapped sparse edit words")
    effective = {side: {key: bf16(arr) for key, arr in coefficients[unit].items()} for side, unit in UNITS.items()}
    words = sum(int(np.count_nonzero(arr[0].view(np.uint32) != arr[1].view(np.uint32)))
                for fields in effective.values() for arr in fields.values())
    require(words == receipt["bf16_changed_words"], "Effective bfloat16 word count differs from the materialization receipt")
    return effective


@contextmanager
def probe(path):
    if path.is_dir():
        yield (lambda name: (path / name).read_bytes())
        return
    with tarfile.open(path, "r:gz") as bundle:
        members = {item.name.removeprefix("./"): item for item in bundle.getmembers() if item.isfile()}
        manifest, = [name for name in members if name.endswith("/probe_manifest.json")]
        prefix = manifest.rsplit("/", 1)[0]
        yield (lambda name: bundle.extractfile(members[f"{prefix}/{name}"]).read())


def activation(hidden, gate, up):
    gate_value = bf16(np.sum(hidden * gate, axis=-1, dtype=np.float64))
    up_value = bf16(np.sum(hidden * up, axis=-1, dtype=np.float64))
    silu = bf16(gate_value / (1 + np.exp(-np.clip(gate_value, -80, 80))))
    return bf16(silu * up_value)


def read_actuator(checkpoint, stats, urdf):
    from measure_alarmclock import arms_from_urdf
    from write_bottle_q0_candidate import ACTIVE, DT, EPS, PREFIX, STATS

    require(sha(stats.read_bytes()) == STATS, "Wrong official normalization statistics")
    table = read_object(stats)["norm_stats"]
    def scale_of(name):
        entry = table[name]
        return (np.asarray(entry["q99"], dtype=float) - np.asarray(entry["q01"], dtype=float) + 1e-6) / 2

    joint_scale = scale_of("action.arm.position")
    grip_scale = scale_of("action.effector.position")
    with checkpoint.open("rb") as file:
        size, = struct.unpack("<Q", file.read(8))
        require(0 < size < 16 * 1024**2, "Unexpected safetensors header size")
        header = json.loads(file.read(size))

        def tensor(name, shape):
            item = header[name]
            require(item["dtype"] == "F32" and item["shape"] == list(shape), "Unexpected actuator tensor")
            start, stop = item["data_offsets"]
            file.seek(8 + size + start)
            return bf16(np.frombuffer(file.read(stop-start), dtype="<f4").reshape(shape)).astype(np.float64)

        gamma = tensor(PREFIX + "norm.weight", (768,))
        readout = tensor("model.action_out_proj.weight", (75, 768))[ACTIVE]
    return {"gamma": gamma, "readout": readout, "dt": DT, "epsilon": EPS,
            "scale": np.r_[joint_scale[:6], grip_scale[0], joint_scale[6:], grip_scale[1]],
            "arms": arms_from_urdf(urdf)}


def local_geometry(residual, change, action, actuator):
    def norm(value):
        scale = np.sqrt(np.mean(value**2, axis=-1, keepdims=True) + actuator["epsilon"])
        return value * actuator["gamma"] / scale

    velocity = (norm(residual + change) - norm(residual)) @ actuator["readout"].T
    delta = actuator["dt"] * actuator["scale"] * velocity.sum(axis=0)
    result = {}
    for side, arm in actuator["arms"].items():
        start = 0 if side == "left" else 7
        def wrist(commands):
            return np.stack([(arm.forward(row[start:start+6])[0] @ arm.tcp_offset)[:3, 3] for row in commands])

        xyz = 1000 * (wrist(action + delta) - wrist(action))
        result[side] = {"mean_z_mm": float(xyz[:, 2].mean()), "first_xyz_mm": xyz[0].tolist(),
                        "maximum_xyz_norm_mm": float(np.linalg.norm(xyz, axis=-1).max())}
    return result


def case_row(rec, hidden, original, coefficients, actuator=None, residual=None, action=None):
    require(hidden.shape[0] == original.shape[0] == 10
            and hidden.shape[1] == original.shape[1] and hidden.shape[2] == HIDDEN
            and original.shape[2] > max(UNITS.values())
            and np.isfinite(hidden).all() and np.isfinite(original).all(), "Incomplete layer-35 activations")
    observed = min(hidden.shape[1], rec["episode_steps"] - rec["timestep"])
    require(observed > 0, "Original recording has no executed action")
    early = min(EARLY, observed)
    h = hidden[:, :early, :]
    residuals = []
    units = {}
    for side, unit in UNITS.items():
        c = coefficients[side]
        native = original[:, :early, unit]
        expected = activation(h, c["gate_proj"][0], c["up_proj"][0])
        candidate = activation(h, c["gate_proj"][1], c["up_proj"][1])
        native_rms = float(np.sqrt(np.mean(native.astype(np.float64) ** 2)))
        calibration_rms = float(np.sqrt(np.mean((native.astype(np.float64) - expected) ** 2)))
        change = candidate[..., None].astype(np.float64) * c["down_proj"][1] - native[..., None].astype(np.float64) * c["down_proj"][0]
        magnitude = np.linalg.norm(change, axis=-1)
        units[side] = {"unit": unit, "native_scalar_rms": native_rms,
                       "reconstruction_error_rms": calibration_rms,
                       "reconstruction_relative_rms": calibration_rms / native_rms if native_rms else None,
                       "reconstruction_exact_fraction": float((native == expected).mean()),
                       "candidate_scalar_rms": float(np.sqrt(np.mean(candidate.astype(np.float64) ** 2))),
                       "early_residual_mean_l2": float(magnitude.mean()), "first_residual_mean_l2": float(magnitude[:, 0].mean())}
        residuals.append(change)
    r, l = residuals
    denominator = float(np.linalg.norm(r.ravel()) * np.linalg.norm(l.ravel()))
    row = {"task": rec["task"], "scene_seed": rec["scene_seed"], "active_arm": rec["arm"],
            "official_original_success": rec["official_success"], "query": rec["chunk_index"], "executed_early_tokens": early,
            "activation_sha256": rec["activation_sha256"], "units": units,
            "combined_early_residual_mean_l2": float(np.linalg.norm(r+l, axis=-1).mean()),
            "right_left_residual_cosine": float(np.sum(r*l)/denominator) if denominator else None}
    if actuator is not None:
        require(residual.shape == hidden.shape and action.shape == (50, 14), "Incomplete original actuator evidence")
        row["frozen_flow_local_wrist_estimate"] = local_geometry(
            residual[:, :early].astype(np.float64), r+l, action[:early].astype(np.float64), actuator)
    return row


def analyze(path, coefficients, actuator=None):
    with probe(path) as read:
        manifest = json.loads(read("probe_manifest.json"))
        require(manifest["original_sha256"] == ORIGINAL and manifest["scope"] in OBSERVED_SCOPES,
                "Expected an original observed Development probe")
        if actuator is not None:
            require(manifest["device"] == "NVIDIA L4", "The actuator calculation is restricted to the recorded L4 states")
        rows = []
        for item in manifest["recordings"]:
            raw = read(item["activation_artifact"])
            require(item["saved_actions_exact"] and sha(raw) == item["activation_sha256"], "Original replay receipt differs")
            with np.load(io.BytesIO(raw), allow_pickle=False) as data:
                residual = data[manifest["raw_signal_keys"]["final_norm_input"]] if actuator is not None else None
                action = data["action"] if actuator is not None else None
                rows.append(case_row(item, data["gate_input"], data["down_input"], coefficients, actuator, residual, action))
    return {"source": path.name, "recorded_device": manifest["device"], "rows": rows}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bilateral-bundle", type=Path, required=True)
    p.add_argument("--tensor-proof", type=Path, required=True)
    p.add_argument("--probe", type=Path, action="append", required=True)
    p.add_argument("--actuator-checkpoint", type=Path)
    p.add_argument("--norm-stats", type=Path)
    p.add_argument("--urdf", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    proof = read_object(a.tensor_proof)
    coefficients = load_edit(a.bilateral_bundle, proof)
    actuator = None
    if a.actuator_checkpoint:
        require(a.norm_stats is not None and a.urdf is not None, "Actuator projection needs the pinned norm stats and URDF")
        actuator = read_actuator(a.actuator_checkpoint, a.norm_stats, a.urdf)
    write_report({"schema": "wsp-bell-observed-frozen-hidden-delta-v1", "checkpoint": proof,
                  "scope": "CPU arithmetic on recorded original hidden inputs. Wrist estimates hold every original flow state fixed.",
                  "sources": [analyze(path, coefficients, actuator) for path in a.probe]}, a.output)


if __name__ == "__main__":
    main()
