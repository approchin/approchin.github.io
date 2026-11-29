#!/usr/bin/env python3
"""CPU-only shared joint-offset check on the two frozen original L4 Alarm Q1 archives."""
import argparse
import json
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from audit_capture import matches_commands, replay
from hammer_kinematics import rotation_error
from measure_alarmclock import arms_from_urdf
from recapture_alarmclock_observed_q1 import read_motion
from replay_bottle_precontact_geometry import COMMAND_LIMITS, left_limits, orientation_residual
from summarize import digest_json, read_object, require, write_report

SOURCES = (
    ("lingbot_alarmclock_l4_official_original_development.tgz", "100c3cc4b8cb97ceb45858188ca7c681c1c9ed1d9b49a0b282e3cfd184b24663",
     "same_device_original", (3300014, 3300028, 3300037), (3300001, 3300013, 3300032)),
    ("lingbot_alarmclock_v6_l4_expansion_originals.tgz", "2052a172451edc70f5e8aa50a98c550fa7bc5414d996a8f9cfe28ce84bddd8c9",
     "alarmclock_l4_v6_expansion_originals", (3300016, 3300034, 3300038), (3300030, 3300031)),
)
STEP = 1e-5


def load(root, stage, arms):
    archived_device = None
    for name, digest, directory, failures, normals in SOURCES:
        arc = root / name
        require(replay.hash_file(arc) == digest, f"Archive SHA mismatch: {name}")
        prefixes = tuple(f"{directory}/seed{s}/candidate/" for s in (*failures, *normals))
        with tarfile.open(arc) as tar:
            tar.extractall(stage, members=(m for m in tar if m.isfile() and (m.name == f"{directory}/same_device_original_summary.json"
                           or m.name.startswith(prefixes) and m.name.endswith((".json", ".jsonl", ".jsonl.gz", "chunk_001.npz")))), filter="data")
        panel = read_object(stage / directory / "same_device_original_summary.json")
        require(panel["complete"] and panel["task"] == "click_alarmclock", "Original panel receipt is incomplete")
        expected = {r["seed"]: r for r in panel["scenes"]}
        for seed in (*failures, *normals):
            folder = stage / directory / f"seed{seed}/candidate"
            episode_path, = (folder / "click_alarmclock/rollouts").glob("*/episode.json")
            ep, _, measured, queries, actions, hashes = read_motion(episode_path.parent, arms)
            server = read_object(folder / "server-source.json")
            archived_device = archived_device or server["gpu_uuid"]
            require(bool(archived_device) and server["gpu_uuid"] == archived_device and server["gpu_name"] == "NVIDIA L4"
                    and server["model_sha256"] == replay.SOURCE_SHA and server["variant"] == "original"
                    and server["policy_precision"] == "bfloat16" and server["lingbot_commit"] == replay.LINGBOT_REVISION,
                    f"Wrong original L4 identity for {seed}")
            q1, row, success = measured["q1"], expected[seed], seed in normals
            require(ep["actual_seed"] == seed and ep["official_success"] is success is row["candidate_success"]
                    and hashes["episode.json"] == row["candidate_episode_sha256"] and row["status"] == "paired"
                    and q1 and q1["physically_closed_at_input"] and not q1["earlier_alarm_contact"] and ep["timesteps"] >= 55,
                    f"Missing five matched executed Q1 commands for {seed}")
            packet = episode_path.parent / "observations/chunk_001.npz"
            _, returned, _ = replay.load_observation(replay.Recording(packet, ep, queries[1]), np)
            require(matches_commands([actions[t] for t in range(50, 55)], returned), f"Raw commands differ for {seed}")
            side = measured["side"]
            q = returned[:5, :6] if side == "left" else returned[:5, 7:13]
            yield seed, success, side, q.astype(float), {**hashes, "q1_packet": replay.hash_file(packet), "source_archive": name}


def fit(rows, arm, limits):
    def pose(q):
        return arm.forward(q)[0] @ arm.tcp_offset

    def jac(q):
        cols = []
        for offset in STEP * np.eye(6):
            high, low = pose(q + offset), pose(q - offset)
            cols.append(np.r_[high[:3, 3] - low[:3, 3], .1 * orientation_residual(high[:3, :3], low[:3, :3])] / (2 * STEP))
        return np.column_stack(cols)

    target = [q for _, success, _, commands, _ in rows if not success for q in commands[1:]]
    require(target and any(r[1] for r in rows), "A failure and a normal control are required for this arm")
    j = np.stack([jac(q) for q in target])
    delta, _, rank, singular = np.linalg.lstsq(j.reshape(-1, 6), np.tile([0., 0., -.005, 0., 0., 0.], len(j)), rcond=None)
    output = []
    for seed, success, _, commands, proof in rows:
        shifted = commands.copy()
        shifted[1:] = (commands[1:] + delta).astype(np.float32)
        assert np.array_equal(shifted[0], commands[0])
        before, after = np.stack([pose(q) for q in commands]), np.stack([pose(q) for q in shifted])
        xyz = 1000 * (after[:, :3, 3] - before[:, :3, 3])
        angle = [float(np.rad2deg(rotation_error(a[:3, :3], b[:3, :3]))) for a, b in zip(before, after)]
        angle[0] = 0.
        output.append({"seed": seed, "official_success": success, "source_sha256": proof, "delta_xyz_mm": xyz.tolist(),
                       "rotation_deg": angle, "all_shifted_joints_within_urdf_limits": bool(np.all((shifted >= limits[:, 0]) & (shifted <= limits[:, 1])))})
    return {"shared_delta_q_rad": delta.tolist(), "shared_delta_inf_deg": float(np.rad2deg(abs(delta).max())),
            "failure_fit_commands": len(j), "jacobian_rank": int(rank), "singular_values": singular.tolist(),
            "exact_xy_orientation_linear_rank": int(np.linalg.matrix_rank(j[:, [0, 1, 3, 4, 5]].reshape(-1, 6))), "cases": output}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--urdf", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), "Choose a fresh output path")
    arms = arms_from_urdf(args.urdf)
    with TemporaryDirectory(prefix="alarm-fk-only-") as directory:
        rows = list(load(args.archive_root, Path(directory), arms))
    report = {"schema": "wsp-alarmclock-shared-q1-fk-v1", "action_indices": list(range(50, 55)), "unchanged_action": 50,
              "archived_same_gpu": "NVIDIA L4", "scope": "Offline geometry of recorded commands; normal cases show forced misfire under the same offset.",
              "jacobian_step_rad": STEP, "orientation_weight_m_per_rad": .1, "target_z_mm": -5.,
              "reference_geometric_tolerances": COMMAND_LIMITS, "urdf_sha256": replay.hash_file(args.urdf),
              "script_sha256": replay.hash_file(Path(__file__)), "by_arm": {
                  side: fit([r for r in rows if r[2] == side], arms[side], left_limits(args.urdf) if side == "left" else arms[side].limits)
                  for side in {r[2] for r in rows}}}
    report["content_sha256"] = digest_json(report)
    write_report(report, args.output)
    print(json.dumps({"path": str(args.output), "sha256": replay.hash_file(args.output)}))


if __name__ == "__main__":
    main()
