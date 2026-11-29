#!/usr/bin/env python3
"""Verify archived prefix interventions and separate first and late TCP effects."""

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import tarfile

import numpy as np

from alarmclock_readout_ablation import tcp_points
from measure_alarmclock import arms_from_urdf
from summarize import require, write_report


ENDPOINTS = ("first_z_mm", "mean_late_z_mm", "late_minus_first_z_mm")


def inspect(path, arms):
    output = {}
    with tarfile.open(path) as archive:
        members = {m.name.removeprefix("./"): m for m in archive if m.isfile()}
        report_name = next(name for name in members if name.endswith("/prefix_probe_result.json"))
        directory = report_name.rsplit("/", 1)[0]
        report = json.load(archive.extractfile(members[report_name]))
        require(len(report["draws"]) == 8, "Expected all eight archived pair-and-draw combinations")
        for row in report["draws"]:
            branch = row["raw_command_archive"]
            raw = archive.extractfile(members[f"{directory}/{branch}"]).read()
            require(hashlib.sha256(raw).hexdigest() == row["raw_command_sha256"], "Recorded branch bytes changed")
            prefix = row["shared_executed_commands"]
            begin = {9: 5, 6: 4}[prefix]
            i = tuple(arms).index(row["arm"])
            with np.load(BytesIO(raw), allow_pickle=False) as bundle:
                require(bundle["same_source_sham"].tobytes() == bundle["native"].tobytes(), "Sham branch changed")
                require(bundle["all_layers"].tobytes() == bundle["direct_image_change"].tobytes(), "Full transfer changed")
                native = bundle["native"]
                reference = tcp_points(native, arms)[:, :prefix]
                measurements = {}
                digests = {}
                for name in bundle.files:
                    cmds = bundle[name]
                    require(cmds.shape == (50, 14) and np.isfinite(cmds).all(), "Unusable returned joint commands")
                    change = (tcp_points(cmds, arms)[:, :prefix] - reference) * 1000
                    first = float(change[i, 0, 2])
                    late = float(change[i, begin:, 2].mean())
                    effect = late - first
                    require(abs(effect - row["delta_from_native_mm"][name]) < 0.0002,
                            f"FK verification differs for {branch} adjustment {name}")
                    measurements[name] = {"first_z_mm": first, "mean_late_z_mm": late,
                                          "late_minus_first_z_mm": effect,
                                          "first_command_max_tcp_shift_mm": float(np.linalg.norm(change[:, 0], axis=1).max()),
                                          "inactive_arm_max_tcp_shift_mm": float(np.linalg.norm(change[1 - i], axis=1).max()),
                                          "max_abs_gripper_delta_in_common_window":
                                              float(np.abs(cmds[:prefix, [6, 13]] - native[:prefix, [6, 13]]).max())}
                    digests[name] = hashlib.sha256(cmds.tobytes()).hexdigest()
            key = (row["rise_seed"], row["comparator_seed"], row["noise_source"])
            require(key not in output, "Duplicate pair and noise combination")
            output[key] = {"arm": row["arm"], "noise_sha256": row["noise_sha256"], "common_executed_commands": prefix,
                           "branches": measurements, "digests": digests}
    return output


def summarize(halves, components):
    require(halves.keys() == components.keys(), "Mismatched physical pairs and noise settings")
    rows = []
    for key, base in halves.items():
        other = components[key]
        require(base["arm"] == other["arm"] and base["noise_sha256"] == other["noise_sha256"]
                and all(base["digests"][name] == other["digests"][name] for name in (
                    "native", "direct_image_change", "same_source_sham", "all_layers")),
                "The two intervention studies do not share exact unchanged controls")
        branches = {**base["branches"], **other["branches"]}
        late = branches["layers_18_to_35"]
        interaction = {name: late[name] - branches["late_keys"][name] - branches["late_values"][name] for name in ENDPOINTS}
        remainder = {name: late[name] - sum(branches[f"layers_{start}_to_{start + 5}"][name]
                                             for start in (18, 24, 30)) for name in ENDPOINTS}
        rows.append({"rise_seed": key[0], "comparator_seed": key[1], "noise_source": key[2],
                     "common_executed_commands": base["common_executed_commands"], "arm": base["arm"],
                     "branches": branches, "late_key_value_interaction_mm": interaction,
                     "late_layer_block_remainder_mm": remainder})
    return {"schema": "wsp-alarmclock-prefix-effect-audit-v1", "matching_control_groups": len(rows), "draws": rows}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("halves", "components", "urdf", "output"):
        ap.add_argument(f"--{name}", type=Path, required=True)
    args = ap.parse_args()
    require(not args.output.exists(), "Choose a new effects evidence path")
    arms = arms_from_urdf(args.urdf)
    write_report(summarize(inspect(args.halves, arms), inspect(args.components, arms)), args.output)
