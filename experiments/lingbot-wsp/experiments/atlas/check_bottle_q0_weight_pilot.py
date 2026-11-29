#!/usr/bin/env python3
"""Compare the original and one candidate on five audited bottle Q0 packets.

Use the existing paired WebSocket servers on loopback. This is a fixed-input
command diagnostic. It returns no simulator trajectories or official scores.
Run with a policy slot reserved for the diagnostic in the existing runtime.
"""

import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np

import audit_capture
import check_policy_interleave as interleave
import hammer_kinematics as fk
from measure_alarmclock import arms_from_urdf
from summarize import is_sha256, read_object, require, write_report


HERE = Path(__file__).resolve().parent
TASK = "pick_dual_bottles"
ASSETS = {"{A}": "001_bottle/base13", "{B}": "001_bottle/base16"}
TARGET = 3500017
PROTECTION = (3200009, 3200008, 3500007, 3200013)
SCENES = (TARGET, *PROTECTION)
SCHEMA = "wsp-bottle-q0-weight-pilot-v1"
STEPS = 50
ANCHOR = 40
WINDOW = slice(40, 47)
paired = interleave.paired
replay = audit_capture.replay


def sha(data):
    return hashlib.sha256(data).hexdigest()


def noise_ok(noise, seed):
    return (isinstance(noise, dict) and type(noise.get("seed")) is int and noise["seed"] == seed and noise.get("shape") == [1, STEPS, 75]
            and noise.get("dtype") == "torch.bfloat16" and is_sha256(noise.get("sha256")))


def audited_observation(seed, root, evidence, cohort):
    observed = cohort == "observed"
    schema = "lingbot-randomized-capture-audit-v1" if observed else "lingbot-randomized-development-capture-v1"
    require(evidence.get("schema") == schema and evidence.get("base_sha256") == paired.SOURCE_SHA
            and (observed or evidence.get("run_seed") == 34), f"invalid {cohort} input audit")
    matches = [row for row in evidence["episodes"] if row["actual_seed"] == seed and row["task"] == TASK]
    require(len(matches) == 1, f"expected one audited native source for seed {seed}")
    row, = matches
    matches = sorted((root / TASK / TASK / "rollouts").glob(f"*_seed{seed}_*/episode.json"))
    require(len(matches) == 1, f"expected one capture episode for seed {seed} below {root}")
    episode_path, = matches
    episode = read_object(episode_path)
    episode_sha = paired.hash_file(episode_path)
    expected_run_seed = 31 if observed else 34
    require(episode.get("task") == TASK and episode.get("actual_seed") == seed and episode.get("run_seed") == expected_run_seed
            and episode.get("setting") == "demo_randomized" and episode.get("scene_parameters") == ASSETS
            and episode["timesteps"] >= STEPS and type(episode["official_success"]) is bool
            and episode["official_success"] == row["official_success"], f"wrong source episode for seed {seed}")
    require(row.get("episode_metadata_matched") is True if observed else row.get("episode_sha256") == episode_sha,
            f"episode metadata does not match the audit for seed {seed}")
    rows = [query for query in row["queries"] if query["chunk_index"] == 0]
    require(len(rows) == 1, f"Q0 audit missing or ambiguous for seed {seed}")
    audit, = rows
    if observed:
        require(all(audit.get(key) is True for key in ("input_and_noise_matched", "executed_commands_matched", "exact")),
                f"observed Q0 was not reproduced exactly for seed {seed}")
    snapshot = episode_path.parent / "observations" / "chunk_000.npz"
    snapshot_sha = paired.hash_file(snapshot)
    require(snapshot_sha == audit["snapshot_sha256"] and audit["timestep"] == 0 and audit["executed_commands"] == STEPS,
            f"archived Q0 snapshot or command coverage differs for seed {seed}")
    queries, actions = audit_capture.timeline(episode_path)
    query = queries[0]
    noise = query["noise"]
    require(query["input_sha256"] == audit["input_sha256"] and noise["sha256"] == audit["noise_sha256"]
            and noise_ok(noise, paired.derived_seed("flow", TASK, seed, 0)), f"archived Q0 fingerprints differ for seed {seed}")
    request, commands, fixed_seed = replay.load_observation(replay.Recording(snapshot, episode, query), np)
    require(audit_capture.matches_commands([actions.get(index) for index in range(STEPS)], commands),
            f"archived actions and original trace differ for seed {seed}")
    source = {"actual_seed": seed, "role": "target" if seed == TARGET else "protection", "cohort": cohort,
              "snapshot": str(snapshot), "snapshot_sha256": snapshot_sha, "episode_sha256": episode_sha,
              "input_sha256": query["input_sha256"], "instruction": episode["instruction"], "noise": noise,
              "original_action_sha256": sha(commands.tobytes())}
    return source, {**request, "wsp_noise_seed": fixed_seed}, commands


def server_identity(client, reference, sha256, variant, *, is_original):
    metadata = client.get_server_metadata()
    require(isinstance(metadata, dict), "service metadata is missing")
    reported_variant = metadata.get("variant")
    require(isinstance(reported_variant, str) and reported_variant and (reported_variant == "original") == is_original
            and (variant is None or variant == reported_variant), "unexpected service model variant")
    expected = {**paired.artifact_identity(reported_variant, sha256), "lingbot_commit": reference.LINGBOT_REVISION,
                "policy_precision": "bfloat16"}
    mismatches = [key for key, value in expected.items() if metadata.get(key) != value]
    require(not mismatches, f"{reported_variant} service differs from the expected paired model in {mismatches}")
    return metadata


def infer(client, reference, request, seconds, label, path, row):
    reference.timed_reset(client, seconds)
    with reference.deadline(seconds, f"{label} bottle Q0 inference"):
        response = client.infer({key: value.copy() if isinstance(value, np.ndarray) else value for key, value in request.items()})
    action = np.asarray(response["action"])
    require(action.shape == (STEPS, 14) and action.dtype == np.float32 and np.isfinite(action).all(),
            f"{label} did not return finite 50×14 float32 actions")
    with path.open("xb") as stream:
        np.save(stream, action, allow_pickle=False)
    noise = response["wsp_noise"]
    row[label] = {"artifact": str(path.relative_to(path.parents[1])), "artifact_sha256": paired.hash_file(path),
                  "action_sha256": sha(action.tobytes()), "shape": list(action.shape), "dtype": str(action.dtype), "noise": noise}
    require(noise_ok(noise, request["wsp_noise_seed"]) and noise == row["source"]["noise"],
            f"{label} BF16 initial noise differs from the audited Q0 noise")
    return action


def measure_actions(original, candidate, arms):
    result = {}
    for side, start in (("left", 0), ("right", 7)):
        arm = arms[side]
        segment = slice(start, start + 6)
        original_pose = np.stack([arm.forward(q.astype(float))[0] @ arm.tcp_offset for q in original[:, segment]])
        candidate_pose = np.stack([arm.forward(q.astype(float))[0] @ arm.tcp_offset for q in candidate[:, segment]])
        difference = (candidate_pose[:, :3, 3] - original_pose[:, :3, 3]) * 1000
        local = np.einsum("tji,tj->ti", original_pose[:, :3, :3], difference)
        position = np.linalg.norm(difference, axis=1)
        angle = np.rad2deg([fk.rotation_error(a, b) for a, b in zip(original_pose[:, :3, :3], candidate_pose[:, :3, :3])])
        joint = candidate[:, segment].astype(float) - original[:, segment]
        grip = candidate[:, start + 6].astype(float) - original[:, start + 6]
        result[side] = {
            "t40_original_tcp_world_m": original_pose[ANCHOR, :3, 3].tolist(),
            "t40_candidate_tcp_world_m": candidate_pose[ANCHOR, :3, 3].tolist(),
            "t40_tcp_delta_in_original_tcp_axes_mm": local[ANCHOR].tolist(),
            "t40_local_y_mm": float(local[ANCHOR, 1]),
            "tcp_delta_in_original_tcp_axes_mm": local.tolist(),
            "tcp_position_delta_norm_mm": position.tolist(), "tcp_rotation_delta_deg": angle.tolist(),
            "max_tcp_position_delta_mm": float(position.max()), "rms_tcp_position_delta_mm": float(np.sqrt(np.mean(position**2))),
            "max_tcp_position_delta_action": int(position.argmax()), "max_tcp_rotation_delta_deg": float(angle.max()),
            "window_max_tcp_position_delta_mm": float(position[WINDOW].max()),
            "window_max_tcp_rotation_delta_deg": float(angle[WINDOW].max()),
            "max_joint_command_delta_rad": float(np.abs(joint).max()), "max_gripper_command_delta": float(np.abs(grip).max()),
        }
    return result


def run(cli):
    runtime = cli.runtime_root.resolve()
    atlas = runtime / "failure_atlas"
    audit_path = cli.input_audit or atlas / "bottle_q0_action_expert_window" / "input_audit.json"
    observed_root = cli.observed_capture or atlas / "bottle_observed_seed_replays"
    development_root = cli.development_root or atlas / "bottle_development_run34"
    urdf = cli.urdf or runtime / "RoboTwin/assets/embodiments/aloha-agilex/urdf/arx5_description_isaac.urdf"
    arms = arms_from_urdf(urdf)
    audit = read_object(audit_path)
    observations = []
    for seed in SCENES:
        cohort = "observed" if seed < 3500000 else "development"
        root = observed_root if cohort == "observed" else development_root
        observations.append(audited_observation(seed, root, audit[cohort], cohort))
    reference = paired.load_phase1(HERE.parent / "phase1" / "phase1_eval.py")
    client_type = interleave.load_client_type(cli.lingbot_root or runtime / "lingbot-vla")
    output = cli.output_dir.resolve()
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    report_path = output / "pilot.json"
    report = {"schema": SCHEMA, "purpose": "fixed_input_command_diagnostic", "task": TASK, "status": "running",
              "expected_scenes": list(SCENES), "original_sha256": paired.SOURCE_SHA, "candidate_sha256": cli.candidate_sha,
              "script_sha256": paired.hash_file(Path(__file__)), "input_audit_sha256": paired.hash_file(audit_path),
              "urdf_sha256": paired.hash_file(urdf), "anchor_action_index": ANCHOR, "window_half_open": [40, 47],
              "ports": {"original": cli.original_port, "candidate": cli.candidate_port}, "services": {}, "scenes": [],
              "started_utc": reference.timestamp()}
    try:
        with (interleave.client_session(client_type, cli.original_port, reference) as original_client,
              interleave.client_session(client_type, cli.candidate_port, reference) as candidate_client):
            report["services"]["original"] = server_identity(original_client, reference, paired.SOURCE_SHA, "original", is_original=True)
            report["services"]["candidate"] = server_identity(candidate_client, reference, cli.candidate_sha, cli.candidate_variant,
                                                               is_original=False)
            write_report(report, report_path)
            for source, request, reference_action in observations:
                seed = source["actual_seed"]
                directory = output / f"seed_{seed}"
                directory.mkdir()
                row = {"source": source, "status": "running"}
                report["scenes"].append(row)
                original = infer(original_client, reference, request, cli.timeout, "original", directory / "original.npy", row)
                row["original_exact"] = original.tobytes() == reference_action.tobytes()
                require(row["original_exact"], f"live original action bytes differ for seed {seed}")
                candidate = infer(candidate_client, reference, request, cli.timeout, "candidate", directory / "candidate.npy", row)
                row["candidate_same_actions"] = original.tobytes() == candidate.tobytes()
                row["measurements"] = measure_actions(original, candidate, arms)
                row["status"] = "paired"
                write_report(report, report_path)
                left, right = (row["measurements"][side] for side in ("left", "right"))
                print(f"{seed} {source['role']} t40 left Y {left['t40_local_y_mm']:+.3f} mm; "
                      f"max left/right TCP {left['max_tcp_position_delta_mm']:.3f}/{right['max_tcp_position_delta_mm']:.3f} mm", flush=True)
        report["status"] = "complete"
        print(f"Saved five fixed-input comparisons to {report_path}", flush=True)
        return 0
    except (Exception, KeyboardInterrupt) as error:
        report.update(status="incomplete", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        report["finished_utc"] = reference.timestamp()
        write_report(report, report_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-root", type=Path, default=Path("/content/lingbot_v1_wsp"))
    parser.add_argument("--candidate-sha", required=True)
    parser.add_argument("--candidate-variant", help="Optional exact variant label from the edited server")
    parser.add_argument("--output-dir", required=True, type=Path, help="New directory for pilot.json and both action arrays")
    parser.add_argument("--input-audit", type=Path, help="Combined original/Development Q0 input_audit.json")
    parser.add_argument("--observed-capture", type=Path, help="Original capture root, containing pick_dual_bottles/")
    parser.add_argument("--development-root", type=Path, help="Development run34 root, containing pick_dual_bottles/")
    parser.add_argument("--lingbot-root", type=Path)
    parser.add_argument("--urdf", type=Path)
    parser.add_argument("--original-port", type=int, default=8040)
    parser.add_argument("--candidate-port", type=int, default=8042)
    parser.add_argument("--timeout", type=int, default=60)
    cli = parser.parse_args()
    if not is_sha256(cli.candidate_sha) or cli.candidate_sha == paired.SOURCE_SHA:
        parser.error("supply the edited checkpoint's SHA-256")
    if not (1 <= cli.original_port <= 65535 and 1 <= cli.candidate_port <= 65535
            and cli.original_port != cli.candidate_port and cli.timeout > 0):
        parser.error("use two distinct valid loopback ports and a positive timeout")
    try:
        return run(cli)
    except (OSError, KeyError, ValueError, RuntimeError, TypeError) as error:
        parser.exit(2, f"Bottle Q0 weight pilot stopped. {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
