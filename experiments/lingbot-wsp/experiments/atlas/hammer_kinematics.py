#!/usr/bin/env python3
"""Offline world-frame hammer-point kinematics for the pinned RoboTwin ALOHA right arm.

Accepts the original atlas episode directory, its containing run, or a .tgz archive.
The returned joint displacement is relative to measured fr_joint1..6, in radians.
"""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import tarfile
import xml.etree.ElementTree as ET

import numpy as np


URDF_SHA256 = "097c59fb19a7b482249c6097df8319586ea7cfd268c015516f103b289a7e761a"
CONFIG_SHA256 = "a4f043d2d4b44cca5ec47fb498a3194da3f87ff9530dcbfdcee1539a44423d57"
JOINTS = tuple(f"fr_joint{i}" for i in range(1, 7))
TASK = "beat_block_hammer"


def rotation(axis, angle):
    x, y, z = axis / np.linalg.norm(axis)
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * skew + (1 - np.cos(angle)) * (skew @ skew)


def transform(rot, xyz):
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = rot, xyz
    return pose


def measured_pose(values):
    xyz = values[:3]
    w, x, y, z = np.asarray(values[3:]) / np.linalg.norm(values[3:])
    rot = np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
                    [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
                    [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])
    return transform(rot, xyz)


def rotation_error(a, b):
    return float(np.arccos(np.clip((np.trace(a.T @ b) - 1) / 2, -1, 1)))


class RightArm:
    def __init__(self, urdf):
        raw = urdf.read_bytes()
        if hashlib.sha256(raw).hexdigest() != URDF_SHA256:
            raise ValueError("URDF does not match the pinned RoboTwin ALOHA-AgileX asset")
        by_child = {joint.find("child").get("link"): joint for joint in ET.fromstring(raw).findall("joint")}
        chain = []
        link = "fr_link6"
        while link in by_child:
            joint = by_child[link]
            origin = joint.find("origin")
            xyz = np.array(origin.get("xyz", "0 0 0").split(), float)
            roll, pitch, yaw = np.array(origin.get("rpy", "0 0 0").split(), float)
            rot = rotation(np.eye(3)[2], yaw) @ rotation(np.eye(3)[1], pitch) @ rotation(np.eye(3)[0], roll)
            name = joint.get("name")
            axis = None
            limits = None
            if joint.get("type") != "fixed":
                if name not in JOINTS or joint.get("type") != "revolute":
                    raise ValueError(f"Unexpected movable joint {name}")
                axis = np.array(joint.find("axis").get("xyz").split(), float)
                lim = joint.find("limit")
                limits = float(lim.get("lower")), float(lim.get("upper"))
            chain.append((name, transform(rot, xyz), axis, limits))
            link = joint.find("parent").get("link")
        self.chain = chain[::-1]
        if link != "footprint" or tuple(name for name, _, axis, _ in self.chain if axis is not None) != JOINTS:
            raise ValueError("Unexpected ALOHA right-arm chain")
        self.limits = np.array([lim for _, _, _, lim in self.chain if lim is not None])
        # Pinned config.yml robot_pose. For this URDF, the last PhysX joint frame
        # and the official TCP's global_trans_matrix each rotate pi about x.
        # Their composition in the URDF fr_link6 coordinates is the identity.
        # compute() checks the resulting convention against every recorded TCP.
        self.base = measured_pose([0, -.65, 0, .707, 0, 0, .707])
        self.tcp_offset = transform(np.eye(3), [.12, 0, 0])

    def forward(self, q):
        current = self.base.copy()
        origins, axes = [], []
        for _, origin, axis, _ in self.chain:
            current = current @ origin
            if axis is not None:
                index = len(axes)
                origins.append(current[:3, 3].copy())
                axes.append(current[:3, :3] @ axis)
                current = current @ transform(rotation(axis, q[index]), [0, 0, 0])
        return current, np.array(origins), np.array(axes)


def read_episode(source, seed):
    filenames = ("episode.json", "trajectory.jsonl", "physics.jsonl.gz")
    if source.is_dir():
        paths = ([source / "episode.json"] if (source / "episode.json").exists() else
                 list(source.rglob(f"*_seed{seed}_*/episode.json")))
        paths = [p for p in paths if json.loads(p.read_text())["task"] == TASK]
        if len(paths) != 1:
            raise ValueError(f"Expected one {TASK} episode for seed {seed}, found {len(paths)}")
        data = [(paths[0].parent / name).read_bytes() for name in filenames]
    else:
        with tarfile.open(source, "r:*") as archive:
            episodes = [m.name for m in archive.getmembers() if f"{TASK}/rollouts/" in m.name
                        and f"_seed{seed}_" in m.name and m.name.endswith("/episode.json")]
            if len(episodes) != 1:
                raise ValueError(f"Expected one {TASK} episode for seed {seed}, found {len(episodes)}")
            prefix = episodes[0].rsplit("/", 1)[0]
            data = [archive.extractfile(f"{prefix}/{name}").read() for name in filenames]
    episode = json.loads(data[0])
    if episode["actual_seed"] != seed or episode["task"] != TASK or episode["scene_parameters"]["{a}"] != "right":
        raise ValueError("Selected scene does not match the requested right-arm hammer episode")
    actions = [x for x in map(json.loads, data[1].splitlines()) if x["event"] == "executed_action"]
    phys = list(map(json.loads, gzip.decompress(data[2]).splitlines()))
    if phys[0]["event"] != "initial":
        raise ValueError("Missing measured scene initialization")
    steps = list(range(episode["timesteps"]))
    if ([x["timestep"] for x in actions] != steps or
            [(x["event"], x["timestep"]) for x in phys[1:]] != [("executed_action", i) for i in steps]):
        raise ValueError("Action and physics step indices do not match")
    q = np.array([r["actual_joint_state_after"][7:13] for r in actions], float)
    return episode, q, phys[0]["state"], [r["state"] for r in phys[1:]]


def function_point(initial, state, field, index):
    config = initial["actors"][field]["local_reference_data"]
    offset = np.array(config["functional_matrix"][index])[:3, 3] * np.asarray(config["scale"])
    return (measured_pose(state["objects"][field]["pose"]) @ np.r_[offset, 1])[:3]


def compute(source, urdf, seed, timestep, displacement, damping=.005, rotation_weight=.1):
    arm = RightArm(urdf)
    episode, qs, initial, states = read_episode(source, seed)
    if not 0 <= timestep < len(qs):
        raise ValueError("Timestep outside this episode")
    target = np.asarray(displacement, dtype=float)
    if target.shape != (3,) or not np.isfinite(target).all() or damping <= 0 or rotation_weight <= 0:
        raise ValueError("Expected a finite xyz displacement, positive damping and rotation weight")
    q = qs[timestep]
    state = states[timestep]
    if "hammer" not in (state["grippers"]["right"]["closed_command_multifinger_objects"] or []):
        raise ValueError("Archived anchor lacks the measured two-finger hammer grasp proxy")
    # Independent check using the official TCP convention at every recorded posture.
    tcp_errors = []
    for frame_q, frame in zip(qs, states):
        predicted = arm.forward(frame_q)[0] @ arm.tcp_offset
        observed = measured_pose(frame["tcp_world"]["right"])
        tcp_errors.append([np.linalg.norm(predicted[:3, 3] - observed[:3, 3]),
                           rotation_error(predicted[:3, :3], observed[:3, :3])])
    tcp_max = np.max(tcp_errors, axis=0)
    if tcp_max[0] > .002 or tcp_max[1] > .01:
        raise ValueError(f"Archived world TCP rejected FK: max error {tcp_max[0]:.6f} m, {tcp_max[1]:.6f} rad")

    link, origins, axes = arm.forward(q)
    head = function_point(initial, state, "hammer", 0)
    block = function_point(initial, state, "block", 1)
    local_head = np.linalg.solve(link, np.r_[head, 1])
    jacobian = np.cross(axes, head - origins).T

    def head_fk(angles):
        return (arm.forward(angles)[0] @ local_head)[:3]

    increments = np.eye(6) * 1e-5
    numerical = np.column_stack([(head_fk(q + dq) - head_fk(q - dq)) / 2e-5 for dq in increments])
    fd_error = float(np.max(np.abs(jacobian - numerical)))
    if fd_error > 1e-6:
        raise ValueError(f"Analytical versus finite-difference Jacobian mismatch: {fd_error}")
    # Check rigid holding around the anchor on independently observed hammer poses.
    neighbors = [i for i in range(max(0, timestep-7), min(len(qs), timestep+8)) if i != timestep
                 and "hammer" in (states[i]["grippers"]["right"]["closed_command_multifinger_objects"] or [])]
    if len(neighbors) < 2:
        raise ValueError("Too few nearby measured grasp samples to validate the hammer attachment")
    rigid_error = max(np.linalg.norm(head_fk(qs[i]) - function_point(initial, states[i], "hammer", 0))
                      for i in neighbors)
    if rigid_error > .005:
        raise ValueError(f"Rigid hammer attachment disagrees with nearby measured poses by {rigid_error:.4f} m")
    # Stack translation and angular preservation. rotation_weight is in metres per radian.
    design = np.vstack([jacobian, rotation_weight * axes.T])
    rhs = np.r_[target, np.zeros(3)]
    delta = np.linalg.solve(design.T @ design + damping**2 * np.eye(6), design.T @ rhs)
    inside_limits = bool(np.all((q + delta >= arm.limits[:, 0]) & (q + delta <= arm.limits[:, 1])))
    if not inside_limits:
        raise ValueError("Requested displacement exceeds the right-arm URDF joint limits")
    next_link = arm.forward(q + delta)[0]
    return {
        "task": TASK, "seed": seed, "action_end_timestep_zero_based": timestep,
        "source_official_success": episode["official_success"], "urdf_sha256": URDF_SHA256,
        "embodiment_config_sha256": CONFIG_SHA256, "joint_names": list(JOINTS),
        "q_right_rad": q.tolist(), "hammer_point_world_m": head.tolist(), "block_point_world_m": block.tolist(),
        "hammer_minus_block_world_m": (head-block).tolist(), "hammer_position_jacobian_m_per_rad": jacobian.tolist(),
        "angular_jacobian_world_rad_per_rad": axes.T.tolist(), "desired_world_delta_m": target.tolist(),
        "right_delta_q_rad": delta.tolist(), "linear_world_delta_m": (jacobian @ delta).tolist(),
        "nonlinear_fk_world_delta_m": (head_fk(q+delta)-head).tolist(),
        "nonlinear_fk_orientation_change_rad": rotation_error(link[:3,:3], next_link[:3,:3]),
        "damping": damping, "rotation_weight_m_per_rad": rotation_weight, "within_urdf_limits": inside_limits,
        "validation": {"archived_tcp_postures": len(qs), "tcp_max_position_error_m": float(tcp_max[0]),
                       "tcp_max_rotation_error_rad": float(tcp_max[1]),
                       "finite_difference_max_error_m_per_rad": fd_error,
                       "adjacent_grasp_postures": neighbors, "rigid_hammer_max_error_m": float(rigid_error)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atlas", type=Path, required=True, help="Episode directory, run root, or atlas .tgz")
    parser.add_argument("--urdf", type=Path, required=True, help="RoboTwin assets/embodiments/aloha-agilex/urdf/arx5_description_isaac.urdf")
    parser.add_argument("--seed", type=int, default=3200000)
    parser.add_argument("--timestep", type=int, default=99, help="Zero-based completed action immediately before the query")
    parser.add_argument("--delta-world-m", nargs=3, type=float, default=[-.035, 0., 0.], metavar=("X", "Y", "Z"))
    parser.add_argument("--output", type=Path, help="Write the JSON report here; stdout by default")
    args = parser.parse_args()
    report = json.dumps(compute(args.atlas, args.urdf, args.seed, args.timestep, args.delta_world_m),
                        indent=2, allow_nan=False) + "\n"
    if args.output is not None:
        args.output.write_text(report, encoding="utf-8")
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
