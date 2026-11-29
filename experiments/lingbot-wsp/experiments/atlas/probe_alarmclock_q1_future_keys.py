#!/usr/bin/env python3
"""Test one Q1 visual-key pathway on the archived 3300037/3300032 L4 pair."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import alarmclock_query_probe as query_probe
from alarmclock_observation_probe import MIN_SHIFT_MM, assemble
from alarmclock_prefix_probe import run_branch
from audit_capture import replay
from measure_alarmclock import arms_from_urdf
from probe_alarmclock_q1_output_residual import KEY_FIELDS, KEY_LAYERS, effects, motion, read_anchors
from probe_phase import original_policy
from replay_alarmclock_q1_counterfactual import GUARD_MM, Q1, START
from run_locked_scene import input_digests
from summarize import digest_json, read_object, require, write_report


FAILURE, NORMAL = 3300037, 3300032
LAYERS = tuple(range(24, 30))
TOKENS = tuple(range(7, 14))
ROWS = tuple(query_probe.ACTION_OFFSET + token for token in TOKENS)
REFERENCE_SHA = "f597b8caf7d1bd73997d3e13139193784a6f433bea361dd1d7e0ab7918ee8fb9"
REFERENCE_ARRAYS = ("failure_native", "normal_native", "donor_rgb_response", "failure_late_keys", "failure_zero_sham")


def source_reference(folder, failure_proof, normal_proof, receipts, urdf_hash):
    path = folder / "counterfactual.json"
    report = read_object(path)
    require(report["schema"] == "wsp-alarmclock-q1-o-proj-residual-v1" and report["original_sha256"] == replay.SOURCE_SHA
            and report["query_index"] == Q1 and report["injected_expert_layer"] == 35
            and report["source_key_layers"] == list(KEY_LAYERS) and report["urdf_sha256"] == urdf_hash
            and report["receipts"] == receipts and report["content_sha256"] == REFERENCE_SHA
            and digest_json({k: v for k, v in report.items() if k != "content_sha256"}) == REFERENCE_SHA,
            "Expected the verified L4 key-drive archive and identical original scene receipts")
    row, = (row for row in report["pairs"] if row["failure"]["seed"] == FAILURE)
    require(row["failure"] == failure_proof and row["matched_normal"] == normal_proof
            and row["native_failure_and_normal_byte_exact"] and row["zero_residual_byte_exact"]
            and row["late_keys_reference_reduces_z"], "Archived pair lacks its verified native and full-key controls")
    source = folder / row["raw_artifact"]
    require(replay.hash_file(source) == row["raw_artifact_sha256"], "Archived full-key actions changed")
    with np.load(source, allow_pickle=False) as arrays:
        commands = {key: arrays[key] for key in REFERENCE_ARRAYS}
    require(all(x.shape == (START, 14) and x.dtype == np.float32 and np.isfinite(x).all() for x in commands.values())
            and commands["failure_native"].tobytes() == commands["failure_zero_sham"].tobytes(),
            "Invalid archived full-key action or sham arrays")
    proof = {"content_sha256": REFERENCE_SHA, "report_file_sha256": replay.hash_file(path),
             "raw_artifact_sha256": row["raw_artifact_sha256"], "source_probe_sha256": report["source_probe_sha256"]}
    return commands, proof, report["runtime"]


def cropped_keys(server, record, observation, torch, device, donor):
    with patch.object(query_probe, "LAYERS", LAYERS):
        return query_probe.selective_replay(server, record, observation, torch, device, donor, ROWS)


def motion_report(native, treated, arms, used):
    result = effects(native, treated, arms, used)
    xyz = motion(treated, arms, used) - motion(native, arms, used)
    magnitude = np.linalg.norm(xyz, axis=-1)
    outside = np.ones(used, dtype=bool)
    outside[TOKENS[0]:TOKENS[-1] + 1] = False
    result.update(command_indices=list(range(START, START + used)),
                  left_tcp_xyz_delta_mm=xyz[0].tolist(), right_tcp_xyz_delta_mm=xyz[1].tolist(),
                  both_arms_max_tcp_delta_outside_t57_t63_mm=float(magnitude[:, outside].max()),
                  mean_left_z_delta_t57_t63_mm=float(xyz[0, TOKENS, 2].mean()))
    return result


def run(args):
    import torch

    urdf, output = args.urdf.resolve(), args.output.resolve()
    require(not output.exists(), "Choose a new future-key probe output path")
    arms = arms_from_urdf(urdf)
    urdf_hash = replay.hash_file(urdf)
    anchors, receipts = read_anchors(args, arms)
    failed, failed_obs, failed_server, failed_proof = anchors[FAILURE]
    normal, normal_obs, normal_server, normal_proof = anchors[NORMAL]
    require(failed.arm == normal.arm == "left" and failed.asset == normal.asset
            and failed.episode["official_success"] is False and normal.episode["official_success"] is True,
            "Expected the same-asset left-arm failure and success")
    failed_used, normal_used = (row["native_q1_executed_commands"] for row in (failed_proof, normal_proof))
    require(failed_used == START and normal_used > TOKENS[-1], "The selected Q1 interval was actually executed in both scenes")
    expected, reference, archived_runtime = source_reference(args.reference, failed_proof, normal_proof, receipts, urdf_hash)
    gpu = torch.cuda.current_device()
    hardware = {"gpu_uuid": str(torch.cuda.get_device_properties(gpu).uuid),
                "torch": str(torch.__version__), "cuda": torch.version.cuda}
    require(hardware == archived_runtime and all(all(meta[k] == x for k, x in hardware.items())
                                                  for meta in (failed_server, normal_server)),
            "The fixed-input experiment requires the archived L4 runtime")
    server, device, revision = original_policy(args.lingbot_root, args.checkpoint, torch)

    native, own_failure = run_branch(server, failed, failed_obs, torch, device)
    protection, own_normal = run_branch(server, normal, normal_obs, torch, device)
    require(native.tobytes() == failed_obs[1].tobytes() == expected["failure_native"].tobytes()
            and protection.tobytes() == normal_obs[1].tobytes() == expected["normal_native"].tobytes(),
            "One of the native L4 replies differs from the executed and archived Q1 source")

    mixed_failure = assemble((normal_obs, failed_obs), (0, 1, 1, 1))
    donor_rgb, success_keys = run_branch(server, failed, mixed_failure, torch, device)
    full_keys, _ = run_branch(server, failed, failed_obs, torch, device, success_keys, KEY_LAYERS, KEY_FIELDS)
    require(donor_rgb.tobytes() == expected["donor_rgb_response"].tobytes()
            and full_keys.tobytes() == expected["failure_late_keys"].tobytes(),
            "Donor images or the established positive full late-key control did not reproduce byte for byte")

    failure_sham = cropped_keys(server, failed, failed_obs, torch, device, own_failure)
    normal_sham = cropped_keys(server, normal, normal_obs, torch, device, own_normal)
    require(failure_sham.tobytes() == native.tobytes() and normal_sham.tobytes() == protection.tobytes(),
            "A/A changed the failure or normal actions")
    localized = cropped_keys(server, failed, failed_obs, torch, device, success_keys)

    mixed_normal = assemble((normal_obs, failed_obs), (1, 0, 0, 0))
    normal_donor_rgb, failure_keys = run_branch(server, normal, mixed_normal, torch, device)
    normal_stress = cropped_keys(server, normal, normal_obs, torch, device, failure_keys)
    control_effect = motion_report(native, full_keys, arms, failed_used)
    target = motion_report(native, localized, arms, failed_used)
    stress = motion_report(protection, normal_stress, arms, normal_used)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".alarmclock-future-keys-", dir=output.parent) as work:
        stage = Path(work) / "report"
        stage.mkdir()
        raw = stage / "q1_3300037_3300032_actions.npz"
        np.savez_compressed(raw, failure_native=native, normal_native=protection,
                            failure_donor_rgb=donor_rgb, failure_full_late_keys=full_keys,
                            failure_sham=failure_sham, normal_sham=normal_sham, failure_selected_keys=localized,
                            normal_donor_rgb=normal_donor_rgb, normal_reciprocal_keys=normal_stress)
        report = {"schema": "wsp-alarmclock-q1-future-prefix-keys-v1", "original_sha256": replay.SOURCE_SHA,
                  "source_probe_sha256": replay.hash_file(Path(__file__).resolve()), "urdf_sha256": urdf_hash,
                  "lingbot_git": revision, "runtime": hardware, "previous_full_key_reference": reference,
                  "query_index": Q1, "failure": failed_proof, "matched_normal": normal_proof,
                  "prefix_key_layers": LAYERS, "action_token_indices": TOKENS, "attention_suffix_rows": ROWS,
                  "attention_scope": "All heads. At each Euler call use recipient Q, suffix K, and all current V; use donor prefix K attention only for the selected rows and layers. Later recipient states can change through denoising.",
                  "normal_stress_scope": "Reciprocal donor visuals generate alternative prefix keys with the normal's state, instruction, and noise held fixed.",
                  "failure_donor_input_sha256": input_digests({**mixed_failure[0], "wsp_noise_seed": mixed_failure[2]}),
                  "normal_stress_input_sha256": input_digests({**mixed_normal[0], "wsp_noise_seed": mixed_normal[2]}),
                  "native_and_both_shams_byte_exact": True, "prior_full_key_and_donor_byte_exact": True,
                  "full_late_key_control": control_effect, "selected_keys_effect": target, "normal_stress_effect": stress,
                  "tcp_guard_mm": GUARD_MM, "directional_z_threshold_mm": MIN_SHIFT_MM,
                  "selected_keys_lower_t55_t56": target["left_late_mean_absolute_z_delta_mm"] <= -MIN_SHIFT_MM,
                  "selected_keys_lower_t57_t63": target["mean_left_z_delta_t57_t63_mm"] <= -MIN_SHIFT_MM,
                  "artifact": raw.name, "artifact_sha256": replay.hash_file(raw),
                  "scope": "Evaluation of commanded TCP motion at fixed originally executed inputs. No simulator outcomes."}
        report["content_sha256"] = digest_json(report)
        write_report(report, stage / "counterfactual.json")
        stage.rename(output)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("original-root", "paired-root", "reference", "lingbot-root", "checkpoint", "urdf", "output"):
        parser.add_argument("--" + flag, type=lambda path: Path(path).resolve(), required=True)
    parser.add_argument("--candidate-receipt", type=lambda path: Path(path).resolve())
    args = parser.parse_args()
    if args.candidate_receipt is None:
        args.candidate_receipt = args.paired_root.parent / "weights/candidate_receipt.json"
    report = run(args)
    print(json.dumps({"report": str(args.output / "counterfactual.json"), "content_sha256": report["content_sha256"]}))
