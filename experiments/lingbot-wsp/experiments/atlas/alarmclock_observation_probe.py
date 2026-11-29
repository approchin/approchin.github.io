#!/usr/bin/env python3
"""Cross verified Development observations offline at an unchanged checkpoint."""

import argparse
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np

from alarmclock_readout_ablation import ARM_SLICES, tcp_points
from audit_capture import audit_development, replay
from measure_alarmclock import TASK, arms_from_urdf
from probe_phase import original_policy
from summarize import read_object, require, write_report


PAIRS = ((3300018, 3300029, 9, "primary"), (3300037, 3300032, 9, "primary"),
         (3300014, 3300013, 9, "primary"), (3300006, 3300027, 9, "non_rising_control"),
         (3300037, 3300024, 6, "near_pose_sensitivity"))
IMAGE_KEYS = tuple(f"observation.images.{name}" for name in replay.CAMERAS)
STATE_KEY = "observation.state"
FACTORS = ("images", "joint_state", "instruction", "initial_noise")
COMBINATIONS = tuple(product((0, 1), repeat=len(FACTORS)))
NATIVE = {(0, 0, 0, 0): 0, (1, 1, 1, 1): 1}
MIN_SHIFT_MM = 3.0


def assemble(observations, bits):
    images, state, language, noise = bits
    original = observations[noise]
    request = {name: observations[images][0][name] for name in IMAGE_KEYS}
    request[STATE_KEY] = observations[state][0][STATE_KEY]
    request["task"] = observations[language][0]["task"]
    return request, original[1], original[2]


def summarize_effects(responses):
    effects = {}
    y = {row["sources"]: row["late_relative_to_first_tcp_mm"] for row in responses}
    for index, factor in enumerate(FACTORS):
        contrasts = []
        for low in COMBINATIONS:
            if low[index]:
                continue
            high = low[:index] + (1,) + low[index + 1:]
            remaining_cues = [x for i, x in enumerate(low[:3]) if i != index]
            contrasts.append({"comparator_sources": low, "rise_sources": high,
                              "native_other_cues": len(set(remaining_cues)) == 1,
                              "signed_effect_mm": y[high] - y[low]})
        native = [row["signed_effect_mm"] for row in contrasts if row["native_other_cues"]]
        values = [row["signed_effect_mm"] for row in contrasts]
        effects[factor] = {"mean_signed_effect_mm": float(np.mean(values)), "effect_range_mm": [min(values), max(values)],
                           "native_other_cues_effects_mm": native,
                           "every_native_other_cues_effect_at_least_3_mm": all(x >= MIN_SHIFT_MM for x in native),
                           "conditional_effects": contrasts}
    return effects


def check_pair(cases, records, rise, comparator, command_count):
    positive, reference = cases[rise], cases[comparator]
    require(positive["eligible"] and positive["window"]["raw_rise_over_10mm"] and not positive["official_success"],
            f"Wrong preselected rising-failure case {rise}")
    if not reference["official_success"]:
        require(reference["eligible"] and not reference["window"]["raw_rise_over_10mm"],
                f"Wrong preselected non-rising failure {comparator}")
    require((positive["asset"], positive["side"]) == (reference["asset"], reference["side"]),
            f"The selected pair {rise}/{comparator} differs in asset or participating arm")
    for case, record in zip((reference, positive), records, strict=True):
        q = case["q1"]
        require(q["physically_closed_at_input"] and not q["earlier_alarm_contact"],
                f"Scene {case['actual_seed']} must be closed at query 1 before first contact")
        require(record.arm == case["side"] and record.asset == case["asset"]
                and record.episode["official_success"] == case["official_success"]
                and record.episode["timesteps"] - record.query["timestep"] >= command_count
                and record.query["input_sha256"] == q["input_sha256"]
                and record.query["noise"]["sha256"] == q["noise_sha256"],
                f"Scene {case['actual_seed']} does not match the physical report and shared command prefix")


def run(args):
    import torch

    out = args.output.resolve()
    require(not out.exists(), "Choose a new directory for the observation diagnosis")
    diagnosis = read_object(args.diagnosis)
    cases = {row["actual_seed"]: row for row in diagnosis["episodes"]}
    require(len(cases) == len(diagnosis["episodes"]) == 32, "Expected the locked Development diagnosis")
    _, verified = audit_development(args.capture.resolve(), [TASK], 32)
    arms = arms_from_urdf(args.urdf)
    prepared = []
    for rise, comparator, command_count, group_kind in PAIRS:
        records = [verified[(TASK, seed, 1)] for seed in (comparator, rise)]
        check_pair(cases, records, rise, comparator, command_count)
        prepared.append((rise, comparator, command_count, group_kind, records,
                         [replay.load_observation(row, np) for row in records]))

    server, device, revision = original_policy(args.lingbot_root, args.checkpoint, torch)
    out.mkdir(parents=True)
    groups = []
    for rise, comparator, command_count, group_kind, records, observations in prepared:
        arm = records[0].arm
        actor = tuple(arms).index(arm)
        joints = [obs[0][STATE_KEY][ARM_SLICES[arm]] for obs in observations]
        input_xyz = np.stack([(arms[arm].forward(q)[0] @ arms[arm].tcp_offset)[:3, 3] for q in joints])
        late_begin = 5 if command_count == 9 else 4
        commands, responses = [], []
        for bits in COMBINATIONS:
            record = records[bits[-1]]
            actual, _ = replay.replay_once(server, record, assemble(observations, bits), (), torch, np, device, False)
            if bits in NATIVE:
                require(actual.tobytes() == observations[NATIVE[bits]][1].tobytes(),
                        f"Native original policy did not exactly reproduce the archived reply for {record.key}")
            xyz = tcp_points(actual, arms)[:, :command_count]
            relative = (xyz - xyz[:, :1]) * 1000
            value = float(relative[actor, late_begin:, 2].mean())
            commands.append(actual)
            responses.append({"sources": bits, "late_relative_to_first_tcp_mm": value,
                              "tcp_relative_to_first_command_mm": {side: relative[i].tolist() for i, side in enumerate(arms)},
                              "noise_sha256": record.query["noise"]["sha256"]})
        artifact = out / f"commands_{comparator}_{rise}.npz"
        with artifact.open("xb") as stream:
            np.savez_compressed(stream, inputs=COMBINATIONS, commands=np.stack(commands))
        groups.append({"comparator_seed": comparator, "rise_seed": rise, "asset": records[0].asset, "arm": arm,
                       "group_kind": group_kind, "shared_executed_commands": command_count,
                       "late_command_interval_one_based": (late_begin + 1, command_count),
                       "active_arm_world_tcp_input_distance_mm": float(np.linalg.norm(input_xyz[1] - input_xyz[0]) * 1000),
                       "active_arm_joint_input_distance_rad": float(np.linalg.norm(joints[1] - joints[0])),
                       "comparator_official_success": cases[comparator]["official_success"],
                       "original_inputs": [cases[x]["q1"] for x in (comparator, rise)],
                       "instructions": [record.episode["instruction"] for record in records],
                       "both_natural_replies_byte_exact": True,
                       "native_motion_gap_mm": responses[-1]["late_relative_to_first_tcp_mm"]
                           - responses[0]["late_relative_to_first_tcp_mm"],
                       "conditional_input_effects": summarize_effects(responses), "responses": responses,
                       "commands_archive": artifact.name, "commands_sha256": replay.hash_file(artifact)})
        print(f"Verified natural replays and all 16 crossed input sets for {rise}/{comparator}", flush=True)
    successful_comparators = [g for g in groups if g["group_kind"] == "primary"]
    consistent_factors = [factor for factor in FACTORS if all(
        g["conditional_input_effects"][factor]["every_native_other_cues_effect_at_least_3_mm"]
        for g in successful_comparators)]
    write_report({"schema": "wsp-alarmclock-offline-observation-cross-v1", "original_sha256": replay.SOURCE_SHA,
                  "lingbot_revision": revision, "purpose": "offline sensitivity of returned commands",
                  "factor_order": FACTORS, "source_order": ("comparator", "rising_failure"),
                  "endpoint": "Active-arm late mean raw TCP Z minus returned command 1 in mm, over the shared executed prefix.",
                  "conditional_screen_mm": MIN_SHIFT_MM,
                  "factors_passing_all_observed_success_pairs": consistent_factors, "pairs": groups},
                 out / "observation_probe_result.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "diagnosis", "urdf", "lingbot-root", "checkpoint", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    run(parser.parse_args())
