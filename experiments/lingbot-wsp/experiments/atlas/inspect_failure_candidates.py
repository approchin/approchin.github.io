#!/usr/bin/env python3
"""Compare observed task conditions in official-original Randomized atlas snapshots.

The inputs are incremental .tgz files from snapshot_baseline.py. Read-only:
the program streams tar members and writes its report to stdout. Pass --json
for per-episode measurements and zero-based action indices into physics.jsonl.gz.
All official outcomes are retained, including cases without usable telemetry.
"""

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath
import tarfile

if __package__:
    from . import summarize as atlas
else:
    import summarize as atlas


# Margins within 1 µm of a spatial boundary are ambiguous after telemetry rounding.
EPS = 1e-6
ACTOR_SOURCES = Path(__file__).resolve().parents[2] / "execution/full_training/robotwin_eval_sources/envs"
SIDES = ("left", "right")


def difference(a, b):
    return [x - y for x, y in zip(a, b)]


def mm(v):
    if isinstance(v, (list, tuple)):
        return [mm(x) for x in v]
    return round(v * 1000, 2)


def box_margin(offset, widths):
    return min(width - abs(v) for v, width in zip(offset, widths))


def first(values):
    return next((i for i, v in enumerate(values) if v), None)


def best_record(vectors, scores, indices=None):
    indices = range(len(scores)) if indices is None else indices
    i = max(indices, key=scores.__getitem__, default=None)
    if i is None:
        return None
    return {"action": i, "offset_mm": mm(vectors[i]), "margin_mm": mm(scores[i])}


def functional(initial, sample, field, index):
    """World translation of Actor.get_functional_point, using the archived local frame."""
    geometry = initial["actors"][field]["local_reference_data"]
    scale = geometry["scale"]
    local = geometry["functional_matrix"][index]
    x, y, z = [local[i][3] * (scale[i] if isinstance(scale, list) else scale) for i in range(3)]
    tx, ty, tz, *q = sample["objects"][field]["pose"]
    length = math.sqrt(sum(v*v for v in q))
    w, a, b, c = [v / length for v in q]
    # v' = v + 2 w (u × v) + 2 u × (u × v), q = (w,u).
    i, j, k = b*z-c*y, c*x-a*z, a*y-b*x
    return [tx+x+2*(w*i+b*k-c*j), ty+y+2*(w*j+c*i-a*k), tz+z+2*(w*k+a*j-b*i)]


def touches(sample, body_a, body_b):
    return any({r[0], r[1]} == {body_a, body_b} and r[2] > 0 for r in sample["contacts"])


def proxy(sample, side, actor):
    return actor in sample["grippers"][side]["closed_command_multifinger_objects"]


def both_open(sample):
    return all(sample["grippers"][s]["command"] > 0.8 + EPS for s in SIDES)


def geometry_pattern(margins, enabled):
    if any(m > EPS and ok for m, ok in zip(margins, enabled)):
        return "geometry_and_other_conditions_sampled"
    if any(abs(m) <= EPS for m in margins):
        return "boundary_or_unclassified"
    if any(m > EPS for m in margins):
        return "geometry_only_when_other_condition_absent"
    return "geometry_never_sampled"


def press(initial, states):
    ref = initial["task_reference"]
    side, target = ref["closed_command_side"], ref["actor"]
    center, widths = ref["center_world_m"], ref["half_widths_m"]
    body = initial["actors"][target]["body"]
    finger_labels = {label for g in initial["grippers"].values()
                     for label in g["driven_contact_bodies"] + g["fixed_contact_bodies"]}
    contact_actions, inside, aligned_closed, near_bound = [], [], [], []
    best_contact = None
    tcp_offsets, tcp_distances, closed = [], [], []
    for i, state in enumerate(states):
        command = state["grippers"][side]["command"]
        shut = command < 0.2 - EPS
        closed.append(shut)
        delta = difference(state["tcp_world"][side][:3], center)
        tcp_offsets.append(delta)
        tcp_distances.append(math.dist(delta, [0, 0, 0]))
        points = [p for row in state["contacts"] if body in row[:2] and finger_labels.intersection(row[:2])
                  for p in row[3]]
        if not points:
            continue
        contact_actions.append(i)
        delta = max((difference(p, center) for p in points), key=lambda d: box_margin(d, widths))
        margin = box_margin(delta, widths)
        if best_contact is None or margin > best_contact[0]:
            best_contact = (margin, i, delta)
        if margin > EPS:
            inside.append(i)
            if shut:
                aligned_closed.append(i)
        if abs(margin) <= EPS or abs(command - 0.2) <= EPS:
            near_bound.append(i)
    if aligned_closed:
        pattern = "button_contact_and_required_close_sampled"
    elif not contact_actions:
        pattern = "no_sampled_finger_contact_with_device"
    elif near_bound:
        pattern = "boundary_or_unclassified"
    elif not inside:
        pattern = "all_sampled_contacts_outside_button"
    else:
        pattern = "button_contact_without_required_close"
    k = min((i for i, ok in enumerate(closed) if ok), key=tcp_distances.__getitem__, default=None)
    lowest = min((i for i, ok in enumerate(closed)
                  if ok and box_margin(tcp_offsets[i], widths[:2]) > EPS),
                 key=lambda i: tcp_offsets[i][2], default=None)
    # The pinned policy returns 50 actions per query. The state after action
    # 49 precedes query 1. Step 67 is the first alarm-clock success in the
    # discovery tranche, hence this window is descriptive and screening-only.
    q1 = None
    if len(states) > 67:
        q1 = {"from_completed_action": 49, "to_completed_action": 67,
              "tcp_minus_button_start_mm": mm(tcp_offsets[49]), "tcp_minus_button_end_mm": mm(tcp_offsets[67]),
              "tcp_displacement_mm": mm(difference(tcp_offsets[67], tcp_offsets[49]))}
    return {"pattern": pattern, "active_side": side, "button_box_halfwidths_mm": mm(widths),
            "first_command_closed": first(closed), "command_closed_actions": sum(closed),
            "finger_contact_actions": len(contact_actions), "first_finger_contact": next(iter(contact_actions), None),
            "first_button_contact_with_closed_command": next(iter(aligned_closed), None),
            "best_contact": None if best_contact is None else {"action": best_contact[1],
                "offset_mm": mm(best_contact[2]), "margin_mm": mm(best_contact[0])},
            "lowest_closed_tcp_inside_button_xy": None if lowest is None else {"action": lowest,
                "tcp_minus_button_mm": mm(tcp_offsets[lowest]), "tcp_quaternion_wxyz": states[lowest]["tcp_world"][side][3:]},
            "query1_screening_window": q1,
            "nearest_closed_tcp": None if k is None else {"action": k, "distance_mm": mm(tcp_distances[k]),
                                                         "tcp_minus_button_mm": mm(tcp_offsets[k])}}


def hammer(initial, states):
    side = "left" if initial["state"]["objects"]["block"]["pose"][0] < 0 else "right"
    offsets = [difference(functional(initial, s, "hammer", 0), functional(initial, s, "block", 1)) for s in states]
    margins = [box_margin(d, [0.02, 0.02]) for d in offsets]
    contact = [touches(s, "object/hammer", "object/block") for s in states]
    two = [proxy(s, side, "hammer") for s in states]
    pattern = geometry_pattern(margins, contact)
    if pattern == "geometry_never_sampled":
        pattern = "off_target_hammer_block_contact" if any(contact) else "no_xy_alignment_or_hammer_block_contact"
    root_z = initial["state"]["objects"]["hammer"]["pose"][2]
    return {"pattern": pattern, "active_side": side, "xy_halfwidths_mm": [20, 20],
            "first_grasp_proxy": first(two), "grasp_proxy_actions": sum(two),
            "max_hammer_root_rise_mm": mm(max(s["objects"]["hammer"]["pose"][2] for s in states) - root_z),
            "first_hammer_block_contact": first(contact), "hammer_block_contact_actions": sum(contact),
            "first_xy_aligned": first(m > EPS for m in margins),
            "best_xy": best_record(offsets, margins),
            "best_xy_during_contact": best_record(offsets, margins, (i for i, b in enumerate(contact) if b)),
            "query2_input_action99_offset_mm": mm(offsets[99]) if len(states) > 100 else None}


def mug(initial, states):
    values = [s["hanging_mug"] for s in states]
    offsets = [v["mug_minus_rack_midpoint_m"] for v in values]
    heights = [v["mug_point_world_m"][2] for v in values]
    # Three independent strict official geometric inequalities, all in metres.
    margins = [min(box_margin(delta, [0.02, 0.02]), z-0.86) for delta, z in zip(offsets, heights)]
    hand_open = [s["grippers"]["right"]["command"] > 0.8 + EPS for s in states]
    proxies = [proxy(s, "right", "mug") for s in states]
    first_hold = first(proxies)
    opened = next((i for i, ok in enumerate(hand_open) if first_hold is not None and i > first_hold and ok), None)
    rack = [touches(s, "object/mug", "object/rack") for s in states]
    return {"pattern": geometry_pattern(margins, hand_open), "xy_halfwidths_mm": [20, 20],
            "required_z_over_mm": 860, "first_right_grasp_proxy": first_hold, "right_grasp_proxy_actions": sum(proxies),
            "first_reopen_after_proxy": opened, "first_reopen_xy_offset_mm": mm(offsets[opened][:2]) if opened is not None else None,
            "first_reopen_point_z_mm": mm(heights[opened]) if opened is not None else None,
            "first_mug_rack_contact": first(rack), "mug_rack_contact_actions": sum(rack),
            "best_geometry": best_record(offsets, margins),
            "best_open_geometry_after_proxy": best_record(offsets, margins,
               (i for i in range(opened, len(states)) if hand_open[i])) if opened is not None else None}


def microwave(initial, states):
    ref = initial["task_reference"]
    actor = initial["actors"]["microwave"]
    link = actor["local_reference_data"]["contact_points"][0]["base"]
    body = actor["links"][link]
    fingers = set(initial["grippers"]["left"]["driven_contact_bodies"] + initial["grippers"]["left"]["fixed_contact_bodies"])
    contact = [any(body in r[:2] and fingers.intersection(r[:2]) and r[2] for r in s["contacts"]) for s in states]
    q = [s["objects"]["microwave"]["qpos"][0] for s in states]
    k = max(range(len(q)), key=q.__getitem__)
    threshold = ref["threshold"]
    pattern = ("door_threshold_sampled" if q[k] >= threshold + EPS else
               "door_threshold_not_sampled" if q[k] < threshold - EPS else "boundary_or_unclassified")
    return {"pattern": pattern, "handle_link": link, "first_left_handle_link_contact": first(contact),
            "handle_link_contact_actions": sum(contact), "last_left_handle_link_contact": next(
                (i for i in reversed(range(len(contact))) if contact[i]), None),
            "peak_joint0_rad": q[k], "peak_action": k, "required_joint0_rad": threshold,
            "terminal_joint0_rad": q[-1]}


def actor_contacts(initial, states, actor):
    reference = initial["actors"][actor]
    bodies = {reference.get("body"), *reference.get("links", {}).values()} - {None}
    check(bodies, f"Missing physical body labels for {actor}")
    contacts = {}
    for side in SIDES:
        gripper = initial["grippers"][side]
        fingers = set(gripper["driven_contact_bodies"] + gripper["fixed_contact_bodies"])
        sampled = [any(row[2] and fingers.intersection(row[:2]) and bodies.intersection(row[:2])
                       for row in state["contacts"]) for state in states]
        observed = [state["grippers"][side]["closed_command_multifinger_objects"] for state in states]
        holds = [value is not None and actor in value for value in observed]
        contacts[side] = {"first_finger_contact": first(sampled), "finger_contact_actions": sum(sampled),
                          "first_closed_multifinger": first(holds), "closed_multifinger_actions": sum(holds),
                          "closed_multifinger_available_samples": sum(value is not None for value in observed)}
    return contacts


def switch(initial, states):
    threshold = initial["task_reference"]["threshold"]
    positions = [state["objects"]["switch"]["qpos"][0] for state in states]
    peak = max(range(len(positions)), key=positions.__getitem__)
    return {"pattern": geometry_pattern([position - threshold for position in positions], [True] * len(states)),
            "contacts": actor_contacts(initial, states, "switch"), "peak_action": peak,
            "required_joint0_rad": threshold, "peak_joint0_rad": positions[peak],
            "terminal_joint0_rad": positions[-1]}


def bottle_height(initial, states):
    ref = initial["task_reference"]
    poses = [state["objects"]["bottle"] for state in states]
    adjust = ref["kind"] == "functional0_height"
    points = [pose["functional0_world_m"] if adjust else pose["pose"][:3] for pose in poses]
    vertical = [point[2] - ref["threshold"] for point in points]
    if adjust:
        check(ref["qpose_tag"] in (0, 1), "Unexpected adjust_bottle target side")
        side = (-1, 1)[ref["qpose_tag"]]
        horizontal = [point[0] * side - 0.15 for point in points]
        margins = [min(height, x) for height, x in zip(vertical, horizontal)]
    else:
        horizontal = None
        margins = vertical
    best = max(range(len(margins)), key=margins.__getitem__)
    return {"pattern": geometry_pattern(margins, [True] * len(states)),
            "height_reference": ref["kind"], "required_z_mm": mm(ref["threshold"]),
            "peak_z_mm": mm(max(point[2] for point in points)), "first_height_action": first(v > EPS for v in vertical),
            "first_side_action": first(v > EPS for v in horizontal) if adjust else None,
            "best_action": best, "best_point_mm": mm(points[best]), "best_margin_mm": mm(margins[best]),
            "contacts": actor_contacts(initial, states, "bottle")}


def ranking(initial, states):
    gaps, margins, order, enabled = [], [], [], []
    for state in states:
        a, b, c = [state["objects"][f"block{i}"]["pose"][:2] for i in (1, 2, 3)]
        dx1, dy1 = difference(b, a)
        dx2, dy2 = difference(c, b)
        gaps.append([dx1, dy1, dx2, dy2])
        order.append(min(dx1, dx2) > EPS)
        margins.append(min(dx1, dx2, 0.13-dx1, 0.13-dx2, 0.03-abs(dy1), 0.03-abs(dy2)))
        enabled.append(both_open(state))
    return {"pattern": geometry_pattern(margins, enabled), "required_adjacent_xy_mm": "0 < dx < 130 and abs(dy) < 30",
            "first_correct_x_order": first(order), "correct_x_order_actions": sum(order),
            "first_order_and_spacing": first(m > EPS for m in margins), "terminal_both_open": enabled[-1],
            "terminal_adjacent_dx_dy_mm": mm(gaps[-1]), "best_order_and_spacing": best_record(gaps, margins),
            "best_with_both_open": best_record(gaps, margins, (i for i, ok in enumerate(enabled) if ok))}


def phone(initial, states):
    widths = [0.045, 0.04, 0.04]
    offsets = [difference(functional(initial, s, "phone", 0), functional(initial, s, "stand", 0)) for s in states]
    margins = [box_margin(d, widths) for d in offsets]
    enabled = [both_open(s) for s in states]
    acquired = first(any(proxy(s, side, "phone") for side in SIDES) for s in states)
    opened = next((i for i, ok in enumerate(enabled) if acquired is not None and i > acquired and ok), None)
    return {"pattern": geometry_pattern(margins, enabled), "halfwidths_mm": mm(widths),
            "first_phone_grasp_proxy": acquired, "first_both_open_after_proxy": opened,
            "first_reopen_offset_mm": mm(offsets[opened]) if opened is not None else None,
            "best_geometry": best_record(offsets, margins),
            "best_with_both_open": best_record(offsets, margins, (i for i, ok in enumerate(enabled) if ok)),
            "terminal_offset_mm": mm(offsets[-1])}


READERS = {"adjust_bottle": bottle_height, "beat_block_hammer": hammer,
           "blocks_ranking_rgb": ranking, "blocks_ranking_size": ranking,
           "click_alarmclock": press, "click_bell": press, "hanging_mug": mug, "open_microwave": microwave,
           "place_phone_stand": phone, "shake_bottle": bottle_height,
           "shake_bottle_horizontally": bottle_height, "turn_switch": switch}


def check(value, message):
    if not value:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def analyze_physics(ep, meta, raw, reader):
    telemetry = meta["telemetry"]
    check(sha(raw) == telemetry["sha256"], "physics digest mismatch")
    if telemetry["status"] != "complete":
        return {"pattern": "telemetry_incomplete", "status": telemetry["status"]}
    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as stream:
        head = json.loads(next(stream))
        check(head["event"] == "initial" and head["state"] == telemetry["initial"], "physics reset mismatch")
        states = []
        for i, line in enumerate(stream):
            event = json.loads(line)
            check(event.get("event") == "executed_action" and event.get("timestep") == i, "missing executed action")
            state = event["state"]
            check(state["action_index"] == i and not state.get("missing"), "incomplete physics state")
            states.append(state)
    check(len(states) == ep["timesteps"] == telemetry["recorded_steps"] and states, "episode step count mismatch")
    return reader(head["state"], states)


def check_protocol(run, task, diagnose):
    p = run["protocol"]
    check(all(p.get(k) == v for k, v in atlas.EXPECTED_PROTOCOL.items()), f"different source protocol for {task}")
    check(p["arm"]["variant"] == "original" and p["arm"]["model_sha256"] == atlas.CHECKPOINT_SHA,
          f"different source arm for {task}")
    if diagnose:
        check(p["robotwin_file_sha256"][f"envs/{task}.py"] == sha((ACTOR_SOURCES / f"{task}.py").read_bytes()),
              f"local task source differs from archived {task}")


def inspect_archives(paths, tasks, *, readers=None):
    task_readers = READERS if readers is None else readers
    records, declared, identities = {}, {}, {}
    archive_counts = []
    for path in paths:
        protocols, pending, visited = {}, {}, set()
        manifest = None
        reused = 0
        with tarfile.open(path, "r|*") as bundle:
            for member in bundle:
                if not member.isfile():
                    continue
                name = PurePosixPath(member.name)
                if name.as_posix() == "snapshot_manifest.json":
                    manifest = json.load(bundle.extractfile(member))
                    check(manifest["schema"] == "lingbot-atlas-archive-v1", "unknown archive schema")
                    for slot, receipt in manifest["committed"].items():
                        check(slot not in declared or declared[slot] == receipt, f"conflicting receipt for {slot}")
                        declared[slot] = receipt
                    continue
                parts = name.parts
                if len(parts) == 3 and parts[0] == "runs" and name.name == "run.json":
                    task = parts[1]
                    check_protocol(json.load(bundle.extractfile(member)), task, task in tasks)
                    protocols[task] = True
                    continue
                if len(parts) != 6 or parts[0] != "runs" or parts[1] != parts[2] or parts[3] != "rollouts":
                    continue
                task = parts[1]
                required = {"episode.json", "atlas.json", "physics.jsonl.gz"} if task in tasks else {"episode.json"}
                if name.name not in required:
                    continue
                data = pending.setdefault(name.parent, {})
                check(name.name not in data, f"repeated tar member {name}")
                data[name.name] = bundle.extractfile(member).read()
                if data.keys() != required:
                    continue
                del pending[name.parent]
                ep = json.loads(data["episode.json"])
                slot = f"{task}/{ep['episode_index']:03d}"
                key = (task, ep["actual_seed"])
                check(manifest is not None and task in protocols and ep["task"] == task, f"missing provenance for {slot}")
                check(ep["setting"] == "demo_randomized" and ep["instruction_type"] == "unseen"
                      and type(ep["official_success"]) is bool, f"invalid episode semantics for {slot}")
                receipt = manifest["committed"][slot]
                check(receipt["path"] == str(name.parent / "episode.json") and receipt["sha256"] == sha(data["episode.json"])
                      and (receipt["actual_seed"], receipt["official_success"]) == (key[1], ep["official_success"]), slot)
                check(slot not in visited, f"repeated slot in archive {slot}")
                visited.add(slot)
                physics_digest = sha(data["physics.jsonl.gz"]) if task in tasks else None
                identity = (slot, receipt["sha256"], physics_digest)
                if key in identities:
                    check(identity == identities[key], f"conflicting duplicate task and seed {key}")
                    reused += 1
                    continue
                identities[key] = identity
                row = {"seed": key[1], "success": ep["official_success"], "steps": ep["timesteps"], "slot": slot,
                       "archive": path.name, "physics_member": str(name.parent / "physics.jsonl.gz"),
                       "scene_parameters": ep["scene_parameters"]}
                if task in tasks:
                    meta = json.loads(data["atlas.json"])
                    check(all(meta[k] == ep[k] for k in atlas.EPISODE_IDENTITY), f"atlas identity mismatch {slot}")
                    row["table_z_bias_m"] = meta["realized_randomization"]["table_z_bias"]
                    row["measurements"] = analyze_physics(ep, meta, data["physics.jsonl.gz"], task_readers[task])
                records[key] = row
        check(manifest is not None and not pending and visited == set(manifest["includes"]), f"incomplete archive {path}")
        archive_counts.append({"archive": path.name, "payloads": len(visited), "duplicate_payloads": reused})
    present = {r["slot"] for r in records.values()}
    by_task = defaultdict(list)
    for (task, seed), row in sorted(records.items()):
        by_task[task].append(row)
    outcomes = {task: {"episodes": len(rows), "successes": sum(r["success"] for r in rows),
                       "failures": sum(not r["success"] for r in rows)} for task, rows in by_task.items()}
    details = {}
    for task in sorted(tasks):
        cases = by_task.get(task, [])
        strata = defaultdict(lambda: {"success_seeds": [], "failure_seeds": []})
        for row in cases:
            params = json.dumps(row["scene_parameters"], sort_keys=True, ensure_ascii=False)
            strata[params]["success_seeds" if row["success"] else "failure_seeds"].append(row["seed"])
        details[task] = {"failure_patterns": dict(Counter(r["measurements"]["pattern"] for r in cases if not r["success"])),
                         "same_expert_arm_and_assets": [{"scene_parameters": json.loads(k), **v} for k, v in strata.items()],
                         "episodes": cases}
    return {"schema": "lingbot-phase2-observed-conditions-v1", "archives": archive_counts,
            "coverage": {"unique_episodes": len(records), "tasks_observed": len(by_task),
                         "official_successes": sum(r["success"] for r in records.values()),
                         "official_failures": sum(not r["success"] for r in records.values()),
                         "episodes_selected_for_physical_review": sum(len(by_task[t]) for t in tasks),
                         "failures_selected_for_physical_review": sum(not r["success"] for t in tasks for r in by_task[t]),
                         "usable_physical_reviews": sum(r["measurements"]["pattern"] != "telemetry_incomplete"
                                                        for t in tasks for r in by_task[t]),
                         "cumulative_manifest_slots_without_payload": len(declared.keys() - present)},
            "conventions": {"scope": "Observational screening. Every included scene has been exposed to diagnosis.",
                            "sample": "Action ends only. The official scorer can also observe intermediate physics substeps.",
                            "grasp_proxy": "A close command and contact with two distinct driven finger links on the same hand.",
                            "offset": "World XYZ, actor functional point minus task target unless a key identifies TCP or adjacent blocks.",
                            "margin": "Smallest signed distance to the applicable geometric boundary. Positive lies inside.",
                            "strata": "Exact expert scene-parameter match. Pose, instruction text, noise and appearance can still differ."},
            "outcomes_by_task": outcomes, "examined_tasks": details}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", nargs="+", type=Path)
    parser.add_argument("--tasks", nargs="+", choices=sorted(READERS), default=sorted(READERS))
    parser.add_argument("--json", action="store_true", help="Print per-episode measurements and evidence locations")
    args = parser.parse_args()
    result = inspect_archives(args.archives, set(args.tasks))
    if args.json:
        print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
        return
    c = result["coverage"]
    print(f"{c['unique_episodes']} unique episodes across {c['tasks_observed']} tasks, "
          f"{c['official_successes']} official successes and {c['official_failures']} failures.")
    print(f"{c['usable_physical_reviews']}/{c['episodes_selected_for_physical_review']} usable physical reviews. "
          f"The selected tasks include {c['failures_selected_for_physical_review']} official failures.")
    if c["cumulative_manifest_slots_without_payload"]:
        print(f"Prior snapshot payloads absent for {c['cumulative_manifest_slots_without_payload']} cumulative slots.")
    print("task\tepisodes\tsuccesses\tfailures\tfailure pattern counts")
    for task, details in result["examined_tasks"].items():
        outcome = result["outcomes_by_task"].get(task, dict(episodes=0, successes=0, failures=0))
        print(task, outcome["episodes"], outcome["successes"], outcome["failures"],
              json.dumps(details["failure_patterns"], sort_keys=True), sep="\t")


if __name__ == "__main__":
    main()
