"""Development-only Phase 1 adapter for passive RoboTwin hanging-mug and microwave measurements.

Select this file as WSP_PHASE1_RUNNER. WSP_SIGNALS_BASE_PHASE1 can point to the
original phase1_eval.py when the Phase 1 and Phase 3 files are staged separately.
The Phase 2 policy service, simulator action loop and scorer remain the original entries.
"""

import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path


SCHEMA = "wsp-robotwin-task-probes-v1"
TASK_HASHES = {
    "hanging_mug": "8793ed6be6a80b18a10690767a1910c3c49a7a9e4887ecbdd48a191ca3e03034",
    "open_microwave": "ad679b7753fc50487ba8034570e3b94aa7bfc84756048b94580fa3d2516a1bd0",
}
REFERENCE_SHA = "1a487e057e240a9c3a165e0e5014a75e0fa834cd8db5f36fa874cf26719633f5"
ROBOTWIN_REV = "13c3c47ff4312dd62484bcd51be034af55c062d1"
ACTOR_HELPERS = {"envs/utils/actor_utils.py": "252d43c526b23adcf4ba549fec64a49f037fc4a24e9edd1998e5f60d3e13d5d9",
                 "envs/utils/create_actor.py": "6bababee8e70da2460b2bbf47d3b5fbb20ccf73368782a7be596a63c962dce6d"}
SAMPLING = "paired_query before executing its chunk; executed_action immediately after the completed command"
REFERENCE_IDS = (0, 1, 2, 4)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scalar(x):
    value = float(x)
    if not math.isfinite(value):
        raise ValueError("Non-finite simulator measurement")
    return value


def xyz(pose):
    return [scalar(pose[i]) for i in range(3)]


def minus(a, b):
    return [x - y for x, y in zip(a, b)]


def contact_points(contacts, source_names, neighbors):
    # Match SAPIEN contact-body entity names as RoboTwin's own contact helpers do.
    # Robot.gripper_name covers fingers from both robots.
    points = {label: [] for label in neighbors}
    for contact in contacts:
        a, b = (body.entity.name for body in contact.bodies)
        if a in source_names:
            other = b
        elif b in source_names:
            other = a
        else:
            continue
        for label, names in neighbors.items():
            if other in names:
                points[label].extend(xyz(p.position) for p in contact.points)
    return points


def hanging_mug(env):
    mug = xyz(env.mug.get_functional_point(0))
    rack_root = xyz(env.rack.get_pose().p)
    rack_tip = xyz(env.rack.get_functional_point(0))
    middle = [(a + b) / 2 for a, b in zip(rack_root, rack_tip)]
    offset = minus(mug, middle)
    result = {
        "mug_function0_world_m": mug, "rack_function0_world_m": rack_tip,
        "rack_midpoint_world_m": middle, "mug_minus_rack_midpoint_m": offset,
        "xy_inside_2cm_each_axis": max(abs(offset[0]), abs(offset[1])) < 0.02,
        "mug_z_minus_0p86_m": mug[2] - 0.86,
        "right_gripper_open": bool(env.is_right_gripper_open()),
        "right_gripper_closed": bool(env.is_right_gripper_close()),
    }
    try:
        lt, rt = xyz(env.robot.get_left_tcp_pose()), xyz(env.robot.get_right_tcp_pose())
        result.update(left_tcp_minus_mug_function0_m=minus(lt, mug), right_tcp_minus_mug_function0_m=minus(rt, mug),
                      right_tcp_minus_rack_function0_m=minus(rt, rack_tip))
    except Exception as exc:
        result["tcp_error"] = f"{type(exc).__name__}: {exc}"
    try:
        points = contact_points(env.scene.get_contacts(), {env.mug.get_name()}, {
            "rack": {env.rack.get_name()}, "table": {env.table.get_name()}, "any_gripper": set(env.robot.gripper_name),
        })
        result["mug_contact_points"] = {name: len(items) for name, items in points.items()}
    except Exception as exc:
        result["contact_error"] = f"{type(exc).__name__}: {exc}"
    return result


def open_microwave(env):
    door = env.microwave
    q = scalar(door.get_qpos()[0])
    low, high = (scalar(v) for v in door.get_qlimits()[0])
    threshold = high * 0.6
    result = {
        "joint0_qpos": q, "joint0_limits": [low, high], "joint0_success_threshold": threshold,
        "joint0_qpos_minus_threshold": q - threshold,
        "joint0_fraction_of_upper": q / high if high != 0 else None,
        "joint0_at_threshold": q >= threshold, "left_gripper_closed": bool(env.is_left_gripper_close()),
    }
    try:
        left = xyz(env.robot.get_left_tcp_pose())
        # The task's expert grasps at 0 then pulls at 4, or re-grasps at 1 and pulls at 2.
        positions = {i: xyz(door.get_contact_point(i)) for i in REFERENCE_IDS}
        result["left_tcp_world_m"] = left
        result["reference_world_m"] = {str(i): value for i, value in positions.items()}
        result["left_tcp_to_reference_m"] = {str(i): math.dist(left, value) for i, value in positions.items()}
    except Exception as exc:
        result["reference_error"] = f"{type(exc).__name__}: {exc}"
        return result
    try:
        # The grasp points belong to articulation links. The articulation's model
        # name alone does not identify the colliding SAPIEN body.
        bases = {i: door.config["contact_points"][i]["base"] for i in REFERENCE_IDS}
        grippers = set(env.robot.gripper_name)
        contacts = env.scene.get_contacts()
        by_link = {name: contact_points(contacts, {door.link_dict[name].entity.name}, {"fingers": grippers})["fingers"]
                   for name in set(bases.values())}
        result["gripper_to_reference_link_contact_points"] = sum(map(len, by_link.values()))
        result["nearest_gripper_contact_to_reference_m"] = {
            str(i): min((math.dist(p, positions[i]) for p in by_link[bases[i]]), default=None) for i in REFERENCE_IDS
        }
    except Exception as exc:
        result["contact_error"] = f"{type(exc).__name__}: {exc}"
    return result


READERS = {"hanging_mug": hanging_mug, "open_microwave": open_microwave}


def observe(base):
    class DevelopmentTrace(base):
        def log_step(self, record):
            if self.task in READERS and record["event"] in {"paired_query", "executed_action"}:
                try:
                    record["task_probe_signals"] = {"task": self.task, **READERS[self.task](self.env)}
                except Exception as exc:
                    record["task_probe_signals_error"] = f"{type(exc).__name__}: {exc}"
            return super().log_step(record)

    return DevelopmentTrace


def summarize(task, executed_rows):
    """Produce one episode's physical diagnostics from already recorded action-end samples."""
    if task not in READERS:
        return None
    samples = [(r["timestep"], r["task_probe_signals"]) for r in executed_rows
               if r["event"] == "executed_action" and r.get("task_probe_signals", {}).get("task") == task]
    failures = sum("task_probe_signals_error" in r for r in executed_rows)
    if not samples:
        return {"samples": 0, "measurement_errors": failures} if failures else None
    result = {"samples": len(samples), "measurement_errors": failures,
              "samples_with_contact_data": sum("contact_error" not in s and
                  ("mug_contact_points" in s or "gripper_to_reference_link_contact_points" in s) for _, s in samples)}
    if task == "hanging_mug":
        close = next((t for t, s in samples if s["right_gripper_closed"]), None)
        opened = next((t for t, s in samples if close is not None and t > close and s["right_gripper_open"]), None)
        released = [(t, s) for t, s in samples if opened is not None and t >= opened]
        contacts = [s["mug_contact_points"] for _, s in released if "mug_contact_points" in s]
        result.update(
            right_first_closed_step=close, right_first_open_after_closed_step=opened,
            first_rack_contact_step=next((t for t, s in samples if s.get("mug_contact_points", {}).get("rack", 0)), None),
            post_open_samples_with_contact_data=len(contacts),
            post_open_rack_contact_samples=sum(c["rack"] > 0 for c in contacts),
            post_open_table_contact_samples=sum(c["table"] > 0 for c in contacts),
            post_open_rack_contact_without_table_or_fingers_samples=sum(
                c["rack"] > 0 and c["table"] == 0 and c["any_gripper"] == 0 for c in contacts),
            peak_mug_function0_z_m=max(s["mug_function0_world_m"][2] for _, s in samples),
            final_mug_minus_rack_midpoint_m=samples[-1][1]["mug_minus_rack_midpoint_m"],
            final_mug_z_minus_0p86_m=samples[-1][1]["mug_z_minus_0p86_m"],
        )
    else:
        fractions = [s["joint0_fraction_of_upper"] for _, s in samples if s["joint0_fraction_of_upper"] is not None]
        distances = [s["left_tcp_to_reference_m"]["0"] for _, s in samples if "left_tcp_to_reference_m" in s]
        contact_distances = [s["nearest_gripper_contact_to_reference_m"]["0"] for _, s in samples
                             if s.get("nearest_gripper_contact_to_reference_m", {}).get("0") is not None]
        result.update(
            peak_joint0_fraction_of_upper=max(fractions, default=None),
            final_joint0_fraction_of_upper=samples[-1][1]["joint0_fraction_of_upper"],
            final_joint0_qpos_minus_threshold=samples[-1][1]["joint0_qpos_minus_threshold"],
            first_reference_link_gripper_contact_step=next(
                (t for t, s in samples if s.get("gripper_to_reference_link_contact_points", 0) > 0), None),
            min_left_tcp_to_reference0_m=min(distances, default=None),
            min_gripper_contact_to_reference0_m=min(contact_distances, default=None),
        )
    return result


def schema():
    return {
        "schema": SCHEMA, "split": "dev", "tasks": list(TASK_HASHES), "sampling": SAMPLING,
        "hanging_mug": {
            "official": "absolute mug functional-point 0 minus rack midpoint below 0.02 m on each XY axis, "
                        "mug point z > 0.86 m and right gripper open",
            "contacts": "Counts of reported SAPIEN contact points between the mug and rack, table or either gripper. "
                        "An isolated sampled contact does not measure sustained rack support.",
        },
        "open_microwave": {
            "official": "joint 0 qpos >= 0.6 * its upper limit, in the simulator's native joint coordinate",
            "reference_ids": {"0": "first expert grasp", "4": "first pull", "1": "fallback grasp", "2": "fallback pull"},
            "contacts": "Either gripper touching a link that carries an expert reference. Distances to each reference "
                        "use the nearest observed contact on that same link, in world metres.",
        },
    }


def summarize_directory(run):
    protocol = json.loads((run / "run.json").read_text())["protocol"]
    if protocol.get("split") != "dev" or protocol.get("task_probe_signals", {}).get("schema") != SCHEMA:
        raise ValueError("Expected a development run with this task-probe schema")
    episodes = []
    for task in protocol["tasks"]:
        if task not in READERS:
            continue
        for path in sorted((run / task / "rollouts").glob("*/episode.json")):
            episode = json.loads(path.read_text())
            if episode["task"] != task:
                raise ValueError(f"Unexpected task in {path}")
            with (path.parent / "trajectory.jsonl").open() as stream:
                actions = [json.loads(line) for line in stream if '"executed_action"' in line]
            if len(actions) != episode["timesteps"]:
                raise ValueError(f"Incomplete trajectory in {path.parent}")
            episodes.append({"task": task, "actual_seed": episode["actual_seed"],
                             "official_success": episode["official_success"], "telemetry": summarize(task, actions)})
    return {"schema": SCHEMA, "checkpoint_sha256": protocol["arm"]["model_sha256"], "episodes": episodes}


# Phase 2 accepts a Phase 1 module path. Delegate the complete evaluation API to
# the pinned implementation and substitute its TracedEnv only while a task runs.
_reference = None


def reference():
    global _reference
    if _reference is None:
        default = Path(__file__).resolve().parents[1] / "phase1" / "phase1_eval.py"
        path = Path(os.environ.get("WSP_SIGNALS_BASE_PHASE1", default)).resolve()
        if digest(path) != REFERENCE_SHA:
            raise ValueError(f"Expected the original Phase 1 evaluator at {path}")
        spec = importlib.util.spec_from_file_location("wsp_task_signals_phase1", path)
        _reference = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_reference)
    return _reference


def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    return observe(reference().TracedEnv) if name == "TracedEnv" else getattr(reference(), name)


def run_protocol(cli):
    if cli.split != "dev":
        raise ValueError("This measurement adapter accepts only the development split")
    result = reference().run_protocol(cli)
    selected = [t for t in cli.tasks if t in TASK_HASHES]
    if not selected:
        raise ValueError("Select hanging_mug or open_microwave for this development measurement")
    if result["robotwin_git"] != ROBOTWIN_REV or any(
        result["robotwin_file_sha256"][f"envs/{t}.py"] != TASK_HASHES[t] for t in selected
    ) or any(digest(cli.robotwin_root / filename) != sha for filename, sha in ACTOR_HELPERS.items()):
        raise ValueError("The simulator task implementation differs from the verified release")
    result["task_probe_signals"] = {"schema": SCHEMA, "observer_sha256": digest(Path(__file__)),
                                    "tasks": selected, "actor_source_sha256": ACTOR_HELPERS, "sampling": SAMPLING}
    return result


def run_task(evaluator, client_type, journal, task):
    if journal.cli.split != "dev":
        raise ValueError("Development measurements require a development journal")
    original = reference()
    previous = original.TracedEnv
    # Phase 2 assigns its paired sampling subclass to our module immediately
    # before invocation. It already inherits the read-only observer class.
    original.TracedEnv = globals().get("TracedEnv") or observe(previous)
    try:
        return original.run_task(evaluator, client_type, journal, task)
    finally:
        original.TracedEnv = previous


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("schema", "summarize"))
    parser.add_argument("run_dir", nargs="?", type=Path)
    args = parser.parse_args()
    if args.command == "summarize" and args.run_dir is None:
        parser.error("summarize requires a development run directory")
    print(json.dumps(schema() if args.command == "schema" else summarize_directory(args.run_dir), indent=2))
