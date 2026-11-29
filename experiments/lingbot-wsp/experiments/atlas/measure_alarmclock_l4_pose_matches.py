#!/usr/bin/env python3
"""Rank verified same-asset L4 Development pairs by their Q1 input pose."""

import argparse
import gzip
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from measure_alarmclock import arms_from_urdf
from probe_alarmclock_q1_shared_fk import SOURCES, load, replay
from summarize import require, write_report


def pose_error(a, b):
    q1, q2 = a[3:], b[3:]
    inner = abs(sum(x * y for x, y in zip(q1, q2, strict=True))) / (math.hypot(*q1) * math.hypot(*q2))
    return {
        "translation_mm": 1000 * math.dist(a[:3], b[:3]),
        "rotation_deg": math.degrees(2 * math.acos(min(1.0, inner))),
    }


def read_example(stage, verified):
    seed, success, side, _, proof = verified
    directory, = [term[2] for term in SOURCES if term[0] == proof["source_archive"]]
    parent = stage / directory / f"seed{seed}/candidate/click_alarmclock/rollouts"
    episode, = parent.glob("*/episode.json")
    actor = json.loads(episode.read_bytes())
    physics = episode.with_name("physics.jsonl.gz")
    require(replay.hash_file(physics) == proof["physics.jsonl.gz"], "Recorded physical source changed")
    with gzip.open(physics, "rt", encoding="utf-8") as stream:
        initial = json.loads(next(stream))["state"]
        row = next(item for item in map(json.loads, stream) if item["timestep"] == 49)["state"]
    return {
        "seed": seed, "official_success": success, "asset": actor["scene_parameters"]["{A}"], "active_arm": side,
        "tcp_world": row["tcp_world"], "button_world": initial["task_reference"]["center_world_m"],
        "finger_qpos_mm": [x * 1000 for x in row["grippers"][side]["finger_qpos"]],
        "q1_packet_sha256": proof["q1_packet"], "source_archive": proof["source_archive"],
    }


def matches(rows):
    ranked = []
    for failure in rows:
        if failure["official_success"]:
            continue
        for normal in rows:
            if (not normal["official_success"] or (failure["asset"], failure["active_arm"])
                    != (normal["asset"], normal["active_arm"])):
                continue
            arm = failure["active_arm"]
            off = "right" if arm == "left" else "left"
            def relative(case):
                return [x - center for x, center in zip(case["tcp_world"][arm][:3], case["button_world"], strict=True)]

            ranked.append({
                "failure_seed": failure["seed"], "control_seed": normal["seed"], "asset": failure["asset"],
                "active_arm": arm, "active_world_pose_error": pose_error(failure["tcp_world"][arm], normal["tcp_world"][arm]),
                "inactive_world_pose_error": pose_error(failure["tcp_world"][off], normal["tcp_world"][off]),
                "button_relative_tcp_error_mm": 1000 * math.dist(relative(failure), relative(normal)),
            })
    return sorted(ranked, key=lambda row: (row["active_world_pose_error"]["translation_mm"],
                                           row["active_world_pose_error"]["rotation_deg"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument("--urdf", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), "Choose a fresh output file")
    arms = arms_from_urdf(args.urdf)
    with TemporaryDirectory(prefix="alarm-l4-pose-matches-") as tmp:
        stage = Path(tmp)
        validated = list(load(args.archive_root, stage, arms))
        rows = [read_example(stage, item) for item in validated]
    report = {
        "schema": "wsp-alarmclock-l4-q1-world-pose-matches-v1",
        "scope": "Previously observed original L4 Development. No new policy forwards or outcomes.",
        "archived_same_gpu": "NVIDIA L4", "input_after_action": 49, "urdf_sha256": replay.hash_file(args.urdf),
        "verified_rows": rows, "same_asset_and_active_arm_pairs": matches(rows),
    }
    write_report(report, args.output)


if __name__ == "__main__":
    main()
