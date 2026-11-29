"""Passive episode telemetry for RoboTwin 13c3c47 and the ALOHA-AgileX embodiment.

Construct after the measured scene reset. Call observe() exactly once after each
executed take_action and pass its result only to the trajectory writer. The
official task may check success between these samples. summary() uses saved
observations only and can run after the simulator closes.
"""

import math
from collections import Counter, defaultdict


SCHEMA = "wsp-robotwin-atlas-telemetry-v1"
SIDES = ("left", "right")

# Current-scene fields assigned by the 50 pinned load_actors implementations.
# The expert and measured scenes share a Python task instance: introspecting all
# its attributes can accidentally capture an actor from the closed expert scene.
TASK_ACTORS = {
    "adjust_bottle": "bottle",
    "beat_block_hammer": "hammer block",
    "blocks_ranking_rgb": "block1 block2 block3",
    "blocks_ranking_size": "block1 block2 block3",
    "click_alarmclock": "alarm",
    "click_bell": "bell",
    "dump_bin_bigbin": "dustbin deskbin sphere_lst",
    "grab_roller": "roller",
    "handover_block": "box target_box",
    "handover_mic": "microphone",
    "hanging_mug": "mug rack",
    "lift_pot": "pot",
    "move_can_pot": "can pot",
    "move_pillbottle_pad": "pillbottle pad",
    "move_playingcard_away": "playingcards",
    "move_stapler_pad": "stapler pad",
    "open_laptop": "laptop",
    "open_microwave": "microwave",
    "pick_diverse_bottles": "bottle1 bottle2",
    "pick_dual_bottles": "bottle1 bottle2",
    "place_a2b_left": "object target_object",
    "place_a2b_right": "object target_object",
    "place_bread_basket": "bread breadbasket",
    "place_bread_skillet": "bread skillet",
    "place_burger_fries": "tray hamburg frenchfries",
    "place_can_basket": "can basket",
    "place_cans_plasticbox": "object1 object2 plasticbox",
    "place_container_plate": "container plate",
    "place_dual_shoes": "left_shoe right_shoe shoe_box",
    "place_empty_cup": "cup coaster",
    "place_fan": "fan pad",
    "place_mouse_pad": "mouse target",
    "place_object_basket": "object basket",
    "place_object_scale": "object scale",
    "place_object_stand": "object displaystand",
    "place_phone_stand": "phone stand",
    "place_shoe": "shoe target_block",
    "press_stapler": "stapler",
    "put_bottles_dustbin": "bottles dustbin",
    "put_object_cabinet": "object cabinet",
    "rotate_qrcode": "qrcode",
    "scan_object": "scanner object",
    "shake_bottle": "bottle",
    "shake_bottle_horizontally": "bottle",
    "stack_blocks_three": "block1 block2 block3",
    "stack_blocks_two": "block1 block2",
    "stack_bowls_three": "bowl1 bowl2 bowl3",
    "stack_bowls_two": "bowl1 bowl2",
    "stamp_seal": "seal target",
    "turn_switch": "switch",
}

# Static actors, contact-point index and axis-aligned half-widths in the official
# click/press conditions. The bell and clock also require the side's close command.
PRESS = {
    "click_alarmclock": ("alarm", 0, (0.03, 0.03, 0.03)),
    "click_bell": ("bell", 0, (0.025, 0.025, 0.03)),
    "press_stapler": ("stapler", 2, (0.03, 0.03, 0.03)),
}

# Necessary height conditions checked at the actor root by the corresponding
# official task. Other success conditions remain in the official evaluator.
HEIGHT = {
    "dump_bin_bigbin": ("deskbin", 1.0),
    "grab_roller": ("roller", 0.80),
    "lift_pot": ("pot", 0.82),
    "shake_bottle": ("bottle", 0.80),
    "shake_bottle_horizontally": ("bottle", 0.80),
}

READ_ERRORS = (AttributeError, IndexError, KeyError, TypeError, ValueError, RuntimeError, OverflowError)


def _number(value):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("nonfinite simulator value")
    return round(value, 7)


def _vector(values, length=None):
    result = [_number(v) for v in values]
    if length is not None and len(result) != length:
        raise ValueError(f"expected {length} coordinates, got {len(result)}")
    return result


def _pose(actor):
    pose = actor.get_pose()
    return _vector(pose.p, 3) + _vector(pose.q, 4)


def _plain(value):
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, float):
        return _number(value)
    if value is None or isinstance(value, (str, int, bool)):
        return value
    raise TypeError(f"unsupported metadata type {type(value).__name__}")


def _read(errors, field, reader, *args):
    try:
        return reader(*args)
    except READ_ERRORS as exc:
        errors[field] = f"{type(exc).__name__}: {exc}"
        return None


def _entity_key(entity):
    # SAPIEN's scene ID identifies the entity behind a rigid body or a link.
    # Keeping the Python entity alive also gives a fallback for older bindings.
    scene_id = getattr(entity, "per_scene_id", None)
    if scene_id is not None:
        return ("scene", int(scene_id))
    return ("entity", id(entity))


def _name(obj):
    return str(obj.name if hasattr(obj, "name") else obj.get_name())


def _limits(actor):
    # A continuous joint can legitimately have infinite bounds.
    return [[_number(v) if math.isfinite(float(v)) else str(float(v)) for v in pair]
            for pair in actor.get_qlimits()]


class Telemetry:
    def __init__(self, env):
        self.env = env
        self.task = str(getattr(env, "task_name", type(env).__name__))
        self._actors = {}
        self._links = {}
        self._bodies = {}
        self._actor_by_body = {}
        self._finger_by_body = {}
        self._driven_fingers = set()
        self._finger_axes = {}
        self._setup_errors = {}
        self._action_errors = Counter()
        self._error_examples = {}
        self._samples = self._complete = self._contact_samples = 0
        self._sequence_complete = True
        self._stats = {}
        self._goal_samples = self._press_contacts = self._press_inside = 0
        self._press_closed_inside = 0
        self._press_borderline = self._command_borderline = False
        self._first_press_point = self._first_inside_point = None
        self._goal_peak = None
        self._goal_peak_step = None
        self._last = None

        actors = {}
        for field in TASK_ACTORS.get(self.task, "").split():
            value = getattr(env, field, None)
            if value is None or (isinstance(value, (list, tuple)) and not value):
                self._setup_errors[f"actors.{field}"] = "missing from measured scene"
                continue
            entries = ([(f"{field}[{i}]", a) for i, a in enumerate(value)]
                       if isinstance(value, (list, tuple)) else [(field, value)])
            for actor_id, actor in entries:
                actors[actor_id] = _read(self._setup_errors, f"actors.{actor_id}",
                                         self._bind_actor, actor_id, actor)
        if not self._actors:
            self._setup_errors["actors"] = f"no task actor roster for {self.task!r}"

        grippers = {side: _read(self._setup_errors, f"grippers.{side}", self._bind_gripper, side)
                    for side in SIDES}
        scene_errors = {}
        scene_bodies = _read(scene_errors, "scene_rigid_entities", self._scene_bodies)
        scene_info = _read(scene_errors, "scene_randomization", self._scene_info)
        initial_joints = _read(self._setup_errors, "initial_articulation_joints", self._initial_joints)
        self._goal = _read(self._setup_errors, "task_reference", self._task_reference, actors)
        initial_state = self._sample()
        self._initial = {
            "schema": SCHEMA, "task": self.task, "actors": actors, "grippers": grippers,
            "initial_articulation_joints": initial_joints,
            "scene_rigid_entities": scene_bodies, "scene_randomization": scene_info,
            "task_reference": self._goal, "state": initial_state,
            "missing": {**self._setup_errors, **scene_errors, **initial_state.get("missing", {})},
            "conventions": {
                "pose": "World [x_m,y_m,z_m,qw,qx,qy,qz]. Floats rounded to seven decimal places.",
                "samples": "The reset snapshot precedes all actions. Action indices start at zero and sample only the last physics substep executed for that action.",
                "contacts": "Nonempty SAPIEN contact manifolds involving a task actor or known gripper. Rows contain two body labels and point count. Finger-to-task rows also contain all world xyz points in metres. Counts describe reported manifolds, without an impulse filter.",
                "object_id": "Task field path in the measured scene. Contact labels distinguish links, fingers, repeats of the same mesh and background entities.",
                "gripper": "command is the normalized RoboTwin gripper command. finger_qpos are measured simulator joint coordinates in roster order.",
                "grasp": "closed_command_multifinger_objects lists task actors contacting at least two distinct driven finger links of the same hand while its command is <0.2. This is a grasp proxy. Direct grasp and load-bearing support are unknown.",
                "diagnosis": "Failure labels describe sampled evidence. The official scorer is authoritative. Missing diagnostic evidence and unclassified failures are retained.",
            },
        }

    def _bind(self, entity, label):
        key = _entity_key(entity)
        self._bodies[key] = (entity, label)
        return label

    def _bind_actor(self, actor_id, actor):
        raw = getattr(actor, "actor", actor)
        links = dict(getattr(actor, "link_dict", {}))
        self._actors[actor_id] = actor
        self._links[actor_id] = links
        meta = {"name": _name(raw), "kind": "articulation" if links else "rigid"}
        config = getattr(actor, "config", None) or {}
        keys = set(getattr(actor, "POINTS", {}).values()) | {"scale"}
        meta["local_reference_data"] = _plain({k: config[k] for k in sorted(keys) if k in config})
        if links:
            meta["links"] = {}
            for name, link in links.items():
                label = self._bind(link.entity, f"object/{actor_id}/{name}")
                meta["links"][name] = label
                self._actor_by_body[label] = actor_id
            meta["active_joint_names"] = [_name(j) for j in raw.get_active_joints()]
            meta["joint_limits"] = _limits(actor)
        else:
            label = self._bind(raw, f"object/{actor_id}")
            self._actor_by_body[label] = actor_id
            meta["body"] = label
        return meta

    def _bind_gripper(self, side):
        robot = self.env.robot
        articulation = getattr(robot, f"{side}_entity")
        joints = [j[0] for j in getattr(robot, f"{side}_gripper")]
        active = list(articulation.get_active_joints())
        if len(active) != len(articulation.get_qpos()):
            raise ValueError("expected single-axis joints in the ALOHA articulation")
        if not joints:
            raise ValueError("no driven gripper joints")
        self._finger_axes[side] = (articulation, [active.index(j) for j in joints])
        driven = [j.child_link for j in joints]
        fixed = [articulation.find_link_by_name(name)
                 for name in getattr(robot, f"{side}_fix_gripper_name", ())]
        bodies = []
        for link in driven + fixed:
            if link is None:
                raise ValueError("missing configured gripper link")
            label = self._bind(link.entity, f"gripper/{side}/{_name(link)}")
            self._finger_by_body[label] = side
            bodies.append(label)
        self._driven_fingers.update(bodies[:len(driven)])
        for link in articulation.get_links():
            entity = link.entity
            if _entity_key(entity) not in self._bodies:
                scope = "robot" if robot.left_entity is robot.right_entity else f"robot/{side}"
                self._bind(entity, f"{scope}/{_name(link)}")
        return {"finger_joint_names": [_name(j) for j in joints],
                "driven_contact_bodies": bodies[:len(driven)], "fixed_contact_bodies": bodies[len(driven):]}

    def _scene_bodies(self):
        inventory = {}
        for i, entity in enumerate(self.env.scene.get_all_actors()):
            if _entity_key(entity) in self._bodies:
                continue
            label = self._bind(entity, f"scene/{i}/{_name(entity)}")
            inventory[label] = _pose(entity)
        return inventory

    def _initial_joints(self):
        robot = self.env.robot
        groups = ({"both": robot.left_entity} if robot.left_entity is robot.right_entity else
                  {side: getattr(robot, f"{side}_entity") for side in SIDES})
        return {label: {"active_joint_names": [_name(j) for j in entity.get_active_joints()],
                        "qpos": _vector(entity.get_qpos())} for label, entity in groups.items()}

    def _scene_info(self):
        env = self.env
        result = {k: getattr(env, k) for k in (
            "table_z_bias", "table_xy_bias", "table_texture", "wall_texture",
            "crazy_random_light", "record_cluttered_objects",
        ) if hasattr(env, k)}
        result["model_fields_after_reset"] = {
            k: v for k, v in vars(env).items()
            if k.endswith(("_id", "_ids", "_modelname")) or k == "model_name"
        }
        return _plain(result)

    def _task_reference(self, actors):
        if self.task in PRESS:
            field, index, widths = PRESS[self.task]
            actor = self._actors[field]
            return {"kind": "press", "actor": field, "contact_point_id": index,
                    "center_world_m": _vector(actor.get_contact_point(index)[:3], 3),
                    "half_widths_m": list(widths),
                    "closed_command_side": (None if self.task == "press_stapler" else
                                            "left" if actor.get_pose().p[0] < 0 else "right")}
        if self.task == "adjust_bottle":
            return {"kind": "functional0_height", "actor": "bottle", "threshold": 0.9,
                    "qpose_tag": int(self.env.qpose_tag)}
        if self.task in HEIGHT:
            actor, threshold = HEIGHT[self.task]
            if self.task in {"shake_bottle", "shake_bottle_horizontally"}:
                threshold += self.env.table_z_bias
            return {"kind": "root_height", "actor": actor, "threshold": _number(threshold)}
        if self.task in {"open_microwave", "turn_switch", "open_laptop"}:
            field = {"open_microwave": "microwave", "turn_switch": "switch", "open_laptop": "laptop"}[self.task]
            low, high = actors[field]["joint_limits"][0]
            if self.task == "open_microwave":
                threshold = 0.6 * high
            elif self.task == "turn_switch":
                threshold = high - 0.05
            else:
                threshold = low + 0.4 * (high - low)
            return {"kind": "joint0", "actor": field, "threshold": _number(threshold)}
        return None

    def _body_label(self, entity):
        key = _entity_key(entity)
        record = self._bodies.get(key)
        if record is not None:
            return record[1]
        return self._bind(entity, f"other/{len(self._bodies)}/{_name(entity)}")

    def _contacts(self):
        rows = []
        for manifold in self.env.scene.get_contacts():
            a, b = (self._body_label(body.entity) for body in manifold.bodies)
            if not (a in self._actor_by_body or b in self._actor_by_body or
                    a in self._finger_by_body or b in self._finger_by_body):
                continue
            points = manifold.points
            if not len(points):
                continue
            a, b = sorted((a, b))
            row = [a, b, len(points)]
            if ((a in self._finger_by_body and b in self._actor_by_body) or
                    (b in self._finger_by_body and a in self._actor_by_body)):
                row.append([_vector(p.position, 3) for p in points])
            rows.append(row)
        return rows

    def _finger_contacts(self, contacts):
        result = {side: defaultdict(set) for side in SIDES}
        for row in contacts or ():
            if len(row) == 4:
                a, b = row[:2]
                finger, obj = (a, b) if a in self._finger_by_body else (b, a)
                result[self._finger_by_body[finger]][self._actor_by_body[obj]].add(finger)
        return result

    def _finger_qpos(self, side):
        articulation, indices = self._finger_axes[side]
        qpos = articulation.get_qpos()
        return [_number(qpos[i]) for i in indices]

    def _sample(self):
        errors = {}
        objects = {}
        for field, actor in self._actors.items():
            values = {"pose": _read(errors, f"{field}.pose", _pose, actor)}
            if self.task == "adjust_bottle" and field == "bottle":
                values["functional0_world_m"] = _read(
                    errors, "bottle.functional0_world_m", lambda: _vector(actor.get_functional_point(0)[:3], 3))
            if self._links[field]:
                values["qpos"] = _read(errors, f"{field}.qpos", lambda: _vector(actor.get_qpos()))
                values["links"] = {name: _read(errors, f"{field}.links.{name}", _pose, link)
                                   for name, link in self._links[field].items()}
            objects[field] = values
        contacts = _read(errors, "contacts", self._contacts)
        touched = self._finger_contacts(contacts)
        grippers = {}
        tcp = {}
        for side in SIDES:
            robot = getattr(self.env, "robot", None)
            tcp[side] = _read(errors, f"tcp.{side}", lambda: _vector(getattr(robot, f"get_{side}_tcp_pose")(), 7))
            command = _read(errors, f"gripper.{side}.command", lambda: _number(getattr(robot, f"get_{side}_gripper_val")()))
            qpos = _read(errors, f"gripper.{side}.finger_qpos", self._finger_qpos, side)
            known = contacts is not None and command is not None and self._attribution_ready()
            candidates = (sorted(field for field, fingers in touched[side].items()
                                 if command < 0.2 and len(fingers & self._driven_fingers) >= 2) if known else None)
            grippers[side] = {"command": command, "finger_qpos": qpos,
                              "closed_command_multifinger_objects": candidates}
        sample = {"tcp_world": tcp, "objects": objects, "grippers": grippers, "contacts": contacts}
        if self.task == "hanging_mug":
            def mug_offset():
                mug = self._actors["mug"].get_functional_point(0)[:3]
                tip = self._actors["rack"].get_functional_point(0)[:3]
                root = self._actors["rack"].get_pose().p
                return {"mug_point_world_m": _vector(mug, 3),
                        "mug_minus_rack_midpoint_m": _vector((m-(r+t)/2 for m, r, t in zip(mug, root, tip)), 3)}
            sample["hanging_mug"] = _read(errors, "hanging_mug.reference", mug_offset)
        if errors:
            sample["missing"] = errors
        return sample

    def _attribution_ready(self):
        return bool(self._actors) and not any(
            field.startswith(("actors", "grippers")) for field in self._setup_errors
        )

    def initial(self):
        return self._initial

    def observe(self):
        sample = self._sample()
        # take_action_cnt is incremented by RoboTwin before the physics loop.
        # Its post-action value ties anchors to the outer runner's trace even
        # after a skipped callback. Pure observation fixtures may omit it.
        counter = getattr(self.env, "take_action_cnt", None)
        step = int(counter) - 1 if counter is not None else self._samples
        if step != self._samples:
            self._sequence_complete = False
            sample.setdefault("missing", {})["action_sequence"] = (
                f"expected zero-based action {self._samples}, observed {step}")
        sample["action_index"] = step
        self._samples += 1
        errors = sample.get("missing", {})
        self._action_errors.update(errors.keys())
        for field, message in errors.items():
            self._error_examples.setdefault(field, message)
        if not errors and not self._setup_errors:
            self._complete += 1
        if sample["contacts"] is not None:
            self._contact_samples += 1
        touched = self._finger_contacts(sample["contacts"])
        for field, values in sample["objects"].items():
            stats = self._stats.setdefault(field, {
                "pose_samples": 0, "max_root_displacement_m": None, "max_root_rise_m": None,
                "first_finger_contact_action": {}, "finger_contact_samples": {s: 0 for s in SIDES},
                "closed_command_multifinger_samples": {s: 0 for s in SIDES},
            })
            pose = values["pose"]
            start = self._initial["state"]["objects"][field]["pose"]
            if pose is not None:
                stats["pose_samples"] += 1
            if pose is not None and start is not None:
                stats["max_root_displacement_m"] = max(stats["max_root_displacement_m"] or 0,
                                                       round(math.dist(pose[:3], start[:3]), 7))
                stats["max_root_rise_m"] = max(stats["max_root_rise_m"] or 0, round(pose[2] - start[2], 7))
            for side in SIDES:
                if field in touched[side]:
                    stats["first_finger_contact_action"].setdefault(side, step)
                    stats["finger_contact_samples"][side] += 1
                if field in (sample["grippers"][side]["closed_command_multifinger_objects"] or ()):
                    stats["closed_command_multifinger_samples"][side] += 1
        self._observe_goal(sample)
        self._last = sample
        return sample

    def _observe_goal(self, sample):
        goal = self._goal
        if not goal:
            return
        actor = goal["actor"]
        if goal["kind"] == "press":
            if sample["contacts"] is None or not self._attribution_ready():
                return
            side = goal["closed_command_side"]
            if side and sample["grippers"][side]["command"] is None:
                return
            self._goal_samples += 1
            points = [p for row in sample["contacts"] if len(row) == 4
                      and any(self._actor_by_body.get(label) == actor for label in row[:2])
                      for p in row[3]]
            self._press_contacts += bool(points)
            if points and self._first_press_point is None:
                self._first_press_point = (sample["action_index"], points[0])
            # Reserve the rounding band around the official strict inequalities.
            # The logged world position and static reference each have 7 decimals.
            inside = None
            for point in points:
                margin = min(w - abs(x-c) for x, c, w in zip(point, goal["center_world_m"], goal["half_widths_m"]))
                if margin > 1e-6:
                    inside = point
                    break
                if margin >= -1e-6:
                    self._press_borderline = True
            if inside is not None:
                self._press_inside += 1
                command = sample["grippers"][side]["command"] if side else None
                self._press_closed_inside += side is None or command < 0.2 - 1e-6
                if side and abs(command - 0.2) <= 1e-6:
                    self._command_borderline = True
                if self._first_inside_point is None:
                    self._first_inside_point = (sample["action_index"], inside)
        else:
            values = sample["objects"].get(actor, {})
            key = {"joint0": "qpos", "functional0_height": "functional0_world_m", "root_height": "pose"}[goal["kind"]]
            vec = values.get(key)
            if vec:
                value = vec[0] if goal["kind"] == "joint0" else vec[2]
                if self._goal_peak is None or value > self._goal_peak:
                    self._goal_peak, self._goal_peak_step = value, sample["action_index"]
                self._goal_samples += 1

    def _failure(self):
        goal = self._goal
        if not self._samples:
            return "unclassified", "unclassified", "no executed-action sample"
        if not self._sequence_complete:
            return "unclassified", "unclassified", "gap in executed-action sequence"
        if goal and self._goal_samples == self._samples:
            if goal["kind"] == "press":
                if not self._press_contacts:
                    return "unclassified", "no_sampled_finger_contact_with_press_object", "press reference and contact rows"
                if not self._press_inside and not self._press_borderline:
                    return "press_alignment", "sampled_contacts_outside_press_region", "press reference and contact-point coordinates"
                if self._press_inside and not (self._press_closed_inside or self._press_borderline or self._command_borderline):
                    return "press_actuation", "sampled_in_region_without_required_close_command", "press reference and gripper command"
            elif self._goal_peak < goal["threshold"] - 1e-6:
                if goal["kind"] == "joint0":
                    return "unclassified", "sampled_joint_below_required_threshold", "maximum sampled joint coordinate and official threshold"
                return "unclassified", "sampled_object_below_required_height", "maximum sampled height at the specified reference and official threshold"
        if self._attribution_ready() and self._contact_samples == self._samples:
            if not any(sum(s["finger_contact_samples"].values()) for s in self._stats.values()):
                return "unclassified", "no_sampled_finger_contact_with_any_task_actor", "full action-end contact coverage with causal stage unresolved"
        return "unclassified", "unclassified", "sampled evidence does not isolate a failure stage"

    def _evidence_rows(self):
        rows = []

        def add(step, text):
            rows.append({"artifact": "physics.jsonl.gz", "timestep": step, "observation": text})

        if self._goal_peak_step is not None:
            goal = self._goal
            quantity = {"joint0": "joint 0 coordinate", "root_height": "root z (m)",
                        "functional0_height": "functional point 0 z (m)"}[goal["kind"]]
            add(self._goal_peak_step,
                f"{goal['actor']} peak sampled {quantity} = {self._goal_peak} across "
                f"{self._goal_samples}/{self._samples} action ends. The official threshold is {goal['threshold']}.")
        if self._goal and self._goal["kind"] == "press" and self._goal_samples:
            anchor = self._first_inside_point or self._first_press_point
            step = anchor[0] if anchor else self._last["action_index"]
            observation = (
                f"{self._goal['actor']} had reported finger contact at {self._press_contacts}/{self._goal_samples} "
                f"action ends, {self._press_inside} with a point inside the press region beyond rounding tolerance, "
                f"{self._press_closed_inside} also satisfying the applicable command condition."
            )
            if anchor:
                observation += f" The sampled world contact at this action was {anchor[1]} m."
            add(step, observation)
        for field, stats in self._stats.items():
            for side, step in sorted(stats["first_finger_contact_action"].items()):
                add(step, f"This action has the first sampled contact between the {side} gripper and {field}. "
                    f"Contact appeared at {stats['finger_contact_samples'][side]} action ends.")
        if self._samples and self._sequence_complete and self._attribution_ready() and self._contact_samples == self._samples:
            if not any(sum(s["finger_contact_samples"].values()) for s in self._stats.values()):
                add(self._samples - 1, f"Across action ends 0 through {self._samples-1}, all "
                    f"{self._samples} contact reads succeeded and none contained a gripper to task-actor point.")
        if self._last is not None and self._last.get("hanging_mug"):
            offset = self._last["hanging_mug"]["mug_minus_rack_midpoint_m"]
            add(self._last["action_index"], f"The terminal mug functional point minus the rack midpoint was {offset} m.")
        if self._last is not None and not rows:
            add(self._last["action_index"], f"Terminal action-end TCP poses in world xyz/wxyz were {self._last['tcp_world']}. "
                f"The missing channel list at this sample was {sorted(self._last.get('missing', {}))}.")
        return rows

    def summary(self, official_success):
        stage, mode, basis = (("not_applicable", "not_applicable", "official success")
                              if official_success else self._failure())
        metrics = {"actors": self._stats, "direct_grasp_state": "unknown", "action_sequence_complete": self._sequence_complete,
                   "contact_attribution_complete": self._attribution_ready()}
        if self._goal is not None:
            metrics["task_reference"] = self._goal
            metrics["task_reference_action_samples"] = self._goal_samples
            if self._goal["kind"] == "press":
                metrics.update(finger_contact_with_press_object_samples=self._press_contacts,
                               in_press_region_samples=self._press_inside,
                               in_press_region_with_required_command_samples=self._press_closed_inside,
                               rounding_boundary_encountered=self._press_borderline or self._command_borderline)
            else:
                metrics["peak_sampled_value"] = self._goal_peak
                metrics["peak_timestep"] = self._goal_peak_step
        if self.task == "hanging_mug" and self._last is not None:
            metrics["terminal_hanging_mug"] = self._last["hanging_mug"]
            metrics["terminal_right_gripper_command"] = self._last["grippers"]["right"]["command"]
        initial_missing = self._initial["missing"]
        return {"schema": SCHEMA, "official_success": bool(official_success),
                "action_samples": self._samples, "complete_action_samples": self._complete,
                "contact_samples": self._contact_samples, "failure_stage": stage,
                "failure_mode": mode, "classification_basis": basis, "evidence": self._evidence_rows(), "metrics": metrics,
                "missing_fields": sorted(initial_missing.keys() | self._action_errors.keys()),
                "initial_missing": initial_missing, "action_missing_counts": dict(self._action_errors),
                "action_missing_examples": dict(self._error_examples)}
