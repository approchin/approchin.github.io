#!/usr/bin/env python3
"""Read the archived 2x2x2x2 original replies and measure the Q1 first-five contrasts."""

import argparse
import hashlib
import io
from itertools import product
import json
from pathlib import Path
import tarfile

import numpy as np

from alarmclock_observation_probe import FACTORS
from alarmclock_readout_ablation import ARM_SLICES, tcp_points
from audit_capture import replay
from measure_alarmclock import arms_from_urdf
from summarize import digest_json, require

ARCHIVE_SHA = "05c0c1d44f1cce9fb42ccb5bcca920fc40812b122d0c10ed3ae7f37f3adc35eb"
BITS = set(product((0, 1), repeat=4))
COUNT = 5


def sha(data):
    return hashlib.sha256(data).hexdigest()


def rounded(value):
    return round(float(value), 6)


def summarize_flips(cases, arm, other, factor_index):
    contrasts = []
    for low in sorted(cases):
        if low[factor_index]:
            continue
        high = low[:factor_index] + (1,) + low[factor_index + 1:]
        diff = cases[high] - cases[low]
        first_z, mean_z = diff[arm, 0, 2], diff[arm, :, 2].mean()
        contrasts.append({"comparator_cue_bits": list(low), "failure_cue_bits": list(high),
                          "effect_mm": rounded(mean_z - first_z), "first_z_effect_mm": rounded(first_z),
                          "absolute_mean_z_effect_mm": rounded(mean_z),
                          "other_wrist_max_displacement_mm": rounded(np.linalg.norm(diff[other], axis=-1).max())})
    effects = [r["effect_mm"] for r in contrasts]
    absolute = [r["absolute_mean_z_effect_mm"] for r in contrasts]
    inactive = [r["other_wrist_max_displacement_mm"] for r in contrasts]
    return {"effect_range_mm": [min(effects), max(effects)], "mean_effect_mm": rounded(np.mean(effects)),
            "positive_zero_negative_counts": [sum(x > 0 for x in effects), sum(x == 0 for x in effects), sum(x < 0 for x in effects)],
            "absolute_mean_z_effect_range_mm": [min(absolute), max(absolute)],
            "other_wrist_max_displacement_range_mm": [min(inactive), max(inactive)], "matched_flips": contrasts}


def from_group(archive, folder, group, arms):
    require(group["both_natural_replies_byte_exact"] and group["shared_executed_commands"] >= COUNT
            and all(x["physically_closed_at_input"] and not x["earlier_alarm_contact"] for x in group["original_inputs"]),
            "Expected a byte-verified matched native early prefix")
    data = archive.extractfile(f"{folder}/{group['commands_archive']}").read()
    require(sha(data) == group["commands_sha256"], "Archived crossed command bytes differ")
    with np.load(io.BytesIO(data), allow_pickle=False) as raw:
        bits, commands = raw["inputs"], raw["commands"]
        require(bits.shape == (16, 4) and {tuple(x) for x in bits} == BITS
                and commands.shape == (16, 50, 14) and commands.dtype == np.float32 and np.isfinite(commands).all(),
                "Expected all sixteen native/crossed replies with full recorded action chunks")
        cases = {tuple(map(int, bit)): 1000 * tcp_points(chunk[:COUNT], arms) for bit, chunk in zip(bits, commands, strict=True)}
    arm = tuple(ARM_SLICES).index(group["arm"])
    # Check all rebuilt early positions against the original archive's independent TCP readout.
    responses = {tuple(r["sources"]): r for r in group["responses"]}
    require(set(responses) == BITS, "Missing old response receipts")
    for bit, xyz in cases.items():
        expected = responses[bit]["tcp_relative_to_first_command_mm"][group["arm"]][:COUNT]
        require(np.allclose(xyz[arm] - xyz[arm, :1], expected, rtol=0, atol=1e-7)
                and responses[bit]["noise_sha256"] == group["original_inputs"][bit[3]]["noise_sha256"],
                "Early TCP or recorded noise identity differs from the archived response")
    q0, q1 = [np.asarray(x["tcp_minus_button_mm"]) for x in group["original_inputs"]]
    native = [rounded(cases[(bit,) * 4][arm, :, 2].mean() - cases[(bit,) * 4][arm, 0, 2]) for bit in (0, 1)]
    return {"comparator_seed": group["comparator_seed"], "failure_seed": group["rise_seed"], "asset": group["asset"],
            "active_arm": group["arm"], "group_kind": group["group_kind"], "commands_sha256": group["commands_sha256"],
            "common_executed_prefix": group["shared_executed_commands"],
            "world_wrist_input_distance_mm": group["active_arm_world_tcp_input_distance_mm"],
            "button_relative_wrist_input_distance_mm": rounded(np.linalg.norm(q1 - q0)),
            "native_first_five_mean_z_minus_first_mm": native,
            "factorial": {key: summarize_flips(cases, arm, 1 - arm, i) for i, key in enumerate(FACTORS)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("crossed-commands", "urdf", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    archive_sha = sha(args.crossed_commands.read_bytes())
    require(archive_sha == ARCHIVE_SHA, "Expected the fixed public A100 crossed-cue archive")
    arms = arms_from_urdf(args.urdf)
    with tarfile.open(args.crossed_commands) as archive:
        path, = (name for name in archive.getnames() if name.endswith("/observation_probe_result.json"))
        report = json.load(archive.extractfile(path))
        require(report["schema"] == "wsp-alarmclock-offline-observation-cross-v1" and report["original_sha256"] == replay.SOURCE_SHA
                and tuple(report["factor_order"]) == FACTORS and report["source_order"] == ["comparator", "rising_failure"],
                "Unexpected original crossed-cue protocol")
        results = [from_group(archive, path.rsplit("/", 1)[0], group, arms)
                   for group in report["pairs"] if group["comparator_official_success"]]
    require(len(results) == 4, "Expected the four successful comparators")
    result = {"schema": "wsp-alarmclock-archived-q1-early-factorial-v1", "archive_sha256": archive_sha,
              "urdf_sha256": sha(args.urdf.read_bytes()), "script_sha256": sha(Path(__file__).read_bytes()),
              "original_checkpoint_sha256": report["original_sha256"], "lingbot_revision": report["lingbot_revision"],
              "factor_order": list(FACTORS), "source_bits": {"0": "successful comparator", "1": "rising failure"},
              "effect_definition": "Flip one factor from comparator to failure; hold the other three fixed. The outcome is mean active-wrist FK Z at tokens 0–4 minus token 0 in mm.",
              "scope": "Both native trajectories executed the five selected action positions. Mixed-cue branches are archived fixed-input model replies.",
              "pairs": results}
    result["content_sha256"] = digest_json(result)
    with args.output.open("x", encoding="utf-8") as f:
        f.write(json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
    print(json.dumps({"path": str(args.output), "pairs": len(results), "sha256": sha(args.output.read_bytes())}))


if __name__ == "__main__":
    main()
