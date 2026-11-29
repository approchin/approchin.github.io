#!/usr/bin/env python3
"""Match original fixed-bottle Q1 inputs and freeze same-position wrist masks."""

import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import tarfile

import numpy as np

from summarize import read_object, require, write_report


TASK = "pick_dual_bottles"
LEFT_FIRST = 64
LEFT_LAST = 128


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def q1_inputs(archive, audit, roles, cohort):
    entries = {}
    for row in audit["episodes"]:
        if row["task"] != TASK or row["actual_seed"] not in roles:
            continue
        query, = (q for q in row["queries"] if q["chunk_index"] == 1)
        entries[row["actual_seed"]] = query
    for member in archive.getmembers():
        parts = PurePosixPath(member.name).parts[-6:]
        if len(parts) != 6 or parts[:3] != (TASK, TASK, "rollouts") or parts[-2:] != ("observations", "chunk_001.npz"):
            continue
        seed = int(parts[3].split("_seed")[1].split("_")[0])
        if seed not in entries:
            continue
        verified = entries.pop(seed)
        raw = archive.extractfile(member).read()
        require(sha(raw) == verified["snapshot_sha256"], f"Archived Q1 packet changed at {seed}")
        with np.load(io.BytesIO(raw), allow_pickle=False) as packet:
            image = packet["cam_left_wrist"]
            state = packet["state"]
        input_hashes = verified["input_sha256"]
        require(image.shape == (240, 320, 3) and image.dtype == np.uint8
                and sha(image.tobytes()) == input_hashes["observation.images.cam_left_wrist"]
                and state.shape == (14,) and sha(state.tobytes()) == input_hashes["observation.state"],
                f"Q1 left wrist image or joint state differs at {seed}")
        yield seed, {"cohort": cohort, "task": TASK, "seed": seed, "role": roles[seed],
                     "left_joints": state[:6].astype(float).tolist(), "left_wrist_sha256": sha(image.tobytes())}
    require(not entries, f"Missing Q1 archived packets: {sorted(entries)}")


def identity(case):
    return {**{k: case[k] for k in ("cohort", "task", "seed")},
            "q1_left_wrist_sha256": case["left_wrist_sha256"]}


def left_indices(values):
    require(isinstance(values, list) and values
            and all(type(i) is int and LEFT_FIRST <= i < LEFT_LAST for i in values)
            and len(set(values)) == len(values), "Expected distinct indices in the left-wrist visual output")
    return sorted(i - LEFT_FIRST for i in values)


def freeze(cases, geometric_proof):
    matched = set()
    pairs = []
    for row in geometric_proof["comparisons"]:
        empty, donor, held, held_donor = (cases[row[key]] for key in (
            "empty_recipient_seed", "empty_donor_seed", "hold_recipient_seed", "hold_donor_seed"))
        require(empty["role"] == "empty_left" and all(c["role"] == "normal_hold" for c in (donor, held, held_donor))
                and empty["seed"] not in matched and held["seed"] != held_donor["seed"],
                "The certified comparison must use one empty recipient and distinct hold controls per branch")
        fg = left_indices(row["foreground_global"])
        bg = left_indices(row["background_global"])
        require(len(fg) == len(bg) and not set(fg) & set(bg), "Certified masks must be disjoint and equal-area")
        matched.add(empty["seed"])
        name = "empty_q1_" + str(empty["seed"])
        pairs.append({"id": name, "role": "empty_from_hold", "recipient": identity(empty), "donor": identity(donor),
                      "foreground": fg, "background": bg,
                      "left_joint_distance_rad": float(np.linalg.norm(np.subtract(empty["left_joints"], donor["left_joints"]))),
                      "visual_evidence": row["evidence"]})
        pairs.append({"id": "protect_" + name, "role": "hold_from_hold", "recipient": identity(held),
                      "donor": identity(held_donor), "foreground": fg, "background": bg, "protects": [name]})
    actual_empty = {seed for seed, row in cases.items() if row["role"] == "empty_left"}
    missing = geometric_proof["unmatched_empty_reasons"]
    require(set(map(int, missing)) == actual_empty - matched and all(isinstance(v, str) and v.strip()
                                                                      for v in missing.values()),
            "Every unavailable donor must be accounted for in the fixed Q1 failure roster")
    return pairs, [{"recipient": identity(cases[int(seed)]), "reason": reason} for seed, reason in sorted(missing.items())]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("observed", "development", "physical", "annotations", "certified-pairs", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    require(not args.output.exists(), "Keep the frozen pairing plan intact")
    physical = read_object(args.physical)
    roles = {e["seed"]: e["q2_state"] for e in physical["scenes"] if e["q2_state"] in ("empty_left", "normal_hold")}
    require(len(roles) == 23, "Expected the fixed-bottle 5 empty and 18 hold Q1 roster")
    with tarfile.open(args.observed) as archive:
        audit = json.load(archive.extractfile("bottle_observed_seed_visual_tokens/native_input_audit.json"))
        old = dict(q1_inputs(archive, audit, roles, "observed"))
    with tarfile.open(args.development) as archive:
        receipt = json.load(archive.extractfile("archive_receipt.json"))
        data = archive.extractfile(receipt["file"]).read()
        require(sha(data) == receipt["sha256"], "Independent Development archive changed")
    with tarfile.open(fileobj=io.BytesIO(data)) as batch:
        audit = json.load(batch.extractfile("native_input_audit.json"))
        new = dict(q1_inputs(batch, audit, roles, "development"))
    require(not old.keys() & new.keys() and old.keys() | new.keys() == roles.keys(), "Q1 cohort identity changed")
    geometric_proof = read_object(args.certified_pairs)
    require(geometric_proof["schema"] == "wsp-bottle-q1-certified-geometry-v1"
            and geometric_proof["selection"] == "Q1 image and pose only",
            "Supply recorded geometry checks completed before action inspection")
    pairs, missing = freeze({**old, **new}, geometric_proof)
    write_report({"schema": "wsp-bottle-q1-token-swap-plan-v1", "pairs": pairs,
                  "unmatched_recipients": missing, "geometry_proof_sha256": sha(args.certified_pairs.read_bytes()),
                  "annotation_sha256": sha(args.annotations.read_bytes()),
                  "observed_archive_sha256": sha(args.observed.read_bytes()),
                  "development_archive_sha256": sha(args.development.read_bytes()),
                  "physical_evidence_sha256": sha(args.physical.read_bytes())}, args.output)


if __name__ == "__main__":
    main()
