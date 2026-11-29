#!/usr/bin/env python3
"""Recompute safety and timing measurements from raw query-probe commands."""

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import tarfile

import numpy as np

from alarmclock_readout_ablation import ARM_SLICES, tcp_points
from hammer_kinematics import rotation_error
from measure_alarmclock import arms_from_urdf
from summarize import require, write_report


def calculate(archive_path, arms):
    draws = []
    with tarfile.open(archive_path) as archive:
        members = {m.name.removeprefix("./"): m for m in archive if m.isfile()}
        key = next(n for n in members if n.endswith("/query_probe_result.json"))
        basepath = key.rsplit("/", 1)[0]
        report = json.load(archive.extractfile(members[key]))
        require(len(report["draws"]) == 8, "Expected the eight observed timing-probe draws")
        for row in report["draws"]:
            raw = archive.extractfile(members[f"{basepath}/{row['raw_archive']}"]).read()
            require(hashlib.sha256(raw).hexdigest() == row["raw_sha256"], "Command archive changed")
            n, arm, late = row["common_executed_commands"], row["arm"], row["late_queries"][0] - 1
            i = tuple(arms).index(arm)
            with np.load(BytesIO(raw), allow_pickle=False) as commands:
                base = commands["native"]
                require(commands["sham"].tobytes() == base.tobytes() and row["unrestricted_archive_exact"],
                        "A required fixed-input attention control failed")
                ref = tcp_points(base, arms)[:, :n]
                reference_rotation = [arms[arm].forward(q[ARM_SLICES[arm]])[0][:3, :3] for q in base[:n]]
                branches = {}
                for label in ("all_queries", "early_queries", "late_queries"):
                    changed = commands[label]
                    require(changed.shape == (50, 14) and np.isfinite(changed).all(), "Unexpected returned commands")
                    delta = (tcp_points(changed, arms)[:, :n] - ref) * 1000
                    late_z = float(delta[i, late:, 2].mean())
                    require(abs(late_z - row["effects"][label]["late_mean_signed_active_z_mm"]) < 0.0002,
                            "Absolute late FK calculation differs from the run-time receipt")
                    rot = [arms[arm].forward(q[ARM_SLICES[arm]])[0][:3, :3] for q in changed[:n]]
                    early_max = float(np.linalg.norm(delta[:, :late], axis=-1).max())
                    inactive_max = float(np.linalg.norm(delta[1-i], axis=-1).max())
                    branches[label] = {"late_absolute_active_z_delta_mm": late_z,
                                       "both_arms_early_max_tcp_delta_mm": early_max,
                                       "inactive_arm_max_tcp_delta_mm": inactive_max,
                                       "late_active_xy_max_delta_mm": float(np.linalg.norm(delta[i, late:, :2], axis=-1).max()),
                                       "active_max_wrist_angle_delta_deg": float(np.rad2deg(max(
                                           rotation_error(a, b) for a, b in zip(reference_rotation, rot)))),
                                       "both_grippers_max_command_delta": float(np.abs(changed[:n, [6, 13]] - base[:n, [6, 13]]).max()),
                                       "passes_observed_target_and_protection": late_z <= -3 and early_max <= 0.5 and inactive_max <= 0.5}
            draws.append({"rise_seed": row["rise_seed"], "comparison_seed": row["comparator_seed"],
                          "noise_source": row["noise_source"], "arm": arm, "shared_commands": n,
                          "effects": branches})
    return {"schema": "wsp-alarmclock-timing-fk-audit-v1", "thresholds_mm": {"late_z_max": -3, "early_max": 0.5,
                                                                        "inactive_max": 0.5}, "draws": draws}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("trace", "urdf", "output"):
        ap.add_argument(f"--{name}", type=Path, required=True)
    args = ap.parse_args()
    require(not args.output.exists(), "Choose a new timing-audit result path")
    write_report(calculate(args.trace, arms_from_urdf(args.urdf)), args.output)
