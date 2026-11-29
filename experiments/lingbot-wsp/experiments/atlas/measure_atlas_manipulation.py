#!/usr/bin/env python3
"""Read-only diagnostics for selected original manipulation tasks.

Supply the original Randomized incremental snapshot archives. --json includes
per-episode measurements, policy commands, sample indices and source names.
Stored outcome and failure labels come from the committed data.
"""

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path, PurePosixPath
import tarfile

import numpy as np

if __package__:
    from . import inspect_failure_candidates as archive
    from .hammer_kinematics import measured_pose
else:
    import inspect_failure_candidates as archive
    from hammer_kinematics import measured_pose


SIDES = ("left", "right")
PICK = {"pick_dual_bottles", "pick_diverse_bottles"}
DEFAULT_TASKS = PICK | {"move_stapler_pad", "place_object_basket"}
CAN_TASKS = {"move_can_pot", "place_can_basket"}
PHASE_TASKS = {
    "stack_blocks_three", "put_bottles_dustbin", "place_object_scale", "handover_mic",
    "place_fan", "stamp_seal", "place_a2b_left", "stack_bowls_three", "place_a2b_right", "place_bread_basket",
    "handover_block", "move_pillbottle_pad", "scan_object", "place_dual_shoes", "open_laptop",
    "place_mouse_pad", "dump_bin_bigbin", "place_container_plate",
    "lift_pot", "place_cans_plasticbox", "press_stapler", "put_object_cabinet", "rotate_qrcode",
    "place_bread_skillet", "place_burger_fries", "place_empty_cup", "place_object_stand", "place_shoe",
}
TASKS = DEFAULT_TASKS | CAN_TASKS | PHASE_TASKS
CONTACT_LIMITS = {
    "load_bearing_support_force": "Action-end contact rows contain positive point counts without force or impulse measurements.",
    "intermediate_scorer_states": "The archive samples completed actions. It lacks the intermediate physics states examined by the official scorer.",
}
FAN_TARGET_LIMIT = {"cached_load_time_pad_target": "The scorer caches the pad position at actor creation. The archive stores the later reset and action-end pad poses, without the cached target vector."}
SEAL_IMPRINT_LIMIT = {"physical_stamp_imprint": "The target is a visual-only box. The scorer and archive contain no imprint measurement."}


def number(x):
    return np.round(np.asarray(x, dtype=float), 5).tolist()


def first(mask):
    indices = np.flatnonzero(mask)
    return int(indices[0]) if len(indices) else None


def last(mask):
    indices = np.flatnonzero(mask)
    return int(indices[-1]) if len(indices) else None


def pose(states, field):
    return np.array([s["objects"][field]["pose"] for s in states])


def finger_evidence(states, field, side):
    touches, proxy = [], []
    for s in states:
        touches.append(any(f"object/{field}" in pair[:2] and
                           any(v.startswith(f"gripper/{side}/") for v in pair[:2]) and pair[2] > 0
                           for pair in s["contacts"]))
        proxy.append(archive.proxy(s, side, field))
    return np.asarray(touches, dtype=bool), np.asarray(proxy, dtype=bool)


def command_data(states, actions):
    raw = np.asarray([a["action"] for a in actions])
    applied = np.array([[s["grippers"][side]["command"] for side in SIDES] for s in states])
    return raw[:, [6, 13]], applied


def pick(initial, states, raw, applied, ep):
    measured, simultaneous, low = {}, np.ones(len(states), dtype=bool), []
    for j, (field, side, target_x) in enumerate((("bottle1", "left", -.06), ("bottle2", "right", .06))):
        points = np.array([archive.functional(initial, s, field, 0) for s in states])
        delta = points[:, :2] - [target_x, -.105]
        high = points[:, 2] > .89
        xy = (np.abs(delta) < .1).all(axis=1)
        ok = high & xy
        touches, proxy = finger_evidence(states, field, side)
        at = int(np.argmax(points[:, 2]))
        measured[side] = {
            "field": field, "asset": ep["scene_parameters"]["{A}" if j == 0 else "{B}"],
            "peak_point0_z_mm": number(1000*points[at, 2]), "peak_action": at,
            "z_margin_at_peak_mm": number(1000*(points[at,2]-.89)),
            "first_raw_close_action": first(raw[:,j] < .2), "raw_command_range": number([min(raw[:,j]),max(raw[:,j])]),
            "first_applied_close_action": first(applied[:,j] < .2), "finger_contact_actions": int(sum(touches)),
            "first_finger_contact": first(touches), "closed_multifinger_actions": int(sum(proxy)),
            "first_closed_multifinger": first(proxy), "last_closed_multifinger": last(proxy),
            "first_point_over_height": first(high), "single_bottle_goal_actions": int(sum(ok)),
            "first_single_bottle_goal": first(ok), "terminal_xy_offset_mm": number(delta[-1]*1000),
            "raw_gripper_at_peak": number(raw[at,j]), "actual_finger_qpos_at_peak_mm":
                number(np.array(states[at]["grippers"][side]["finger_qpos"])*1000)}
        simultaneous &= ok
        if not np.any(high):
            low.append(side)
    return {"observed_pattern": f"height_not_sampled_{'_and_'.join(low)}" if low else
            "both_bottle_goals_sampled" if np.any(simultaneous) else "heights_reached_without_simultaneous_goals",
            "official_geometry": "Each functional point 0 must have z > 890 mm and both horizontal offsets <100 mm in absolute value at the same time.",
            "sides": measured, "simultaneous_goal_actions": int(sum(simultaneous)), "first_simultaneous_goal": first(simultaneous)}


def stapler(initial, states, raw, applied, ep):
    side = ep["scene_parameters"]["{a}"]
    j = SIDES.index(side)
    stapler_pose = pose(states, "stapler")
    d = stapler_pose[:,:3]-pose(states, "pad")[:,:3]
    spread = np.ptp(np.abs(stapler_pose[:,3:]), axis=1)
    xyz = (np.abs(d) < [.02,.02,.01]).all(axis=1)
    orientation = spread < .02
    opened = (applied > .8).all(axis=1)
    contact, proxy = finger_evidence(states, "stapler", side)
    acquired = first(proxy)
    reopened = first((np.arange(len(states)) > acquired) & opened) if acquired is not None else None
    pattern = {
        (True,True): "position_and_orientation_seen_during_open_actions",
        (True,False): "open_position_passed_but_no_open_orientation_pass",
        (False,True): "open_orientation_passed_but_no_open_position_pass",
        (False,False): "neither_position_nor_orientation_passed_while_open",
    }[(bool(np.any(xyz & opened)),bool(np.any(orientation & opened)))]
    def facts(t):
        if t is None:
            return None
        return {"action": t, "root_minus_pad_xyz_mm": number(d[t]*1000), "absolute_quaternion_spread": number(spread[t]),
                "xyz_boundary_margin_mm": number(1000*(np.array([.02,.02,.01])-abs(d[t]))),
                "quaternion_boundary_margin": number(.02-spread[t]), "both_applied_open": bool(opened[t]),
                "raw_gripper_left_right": number(raw[t]), "applied_gripper_left_right": number(applied[t])}
    return {"observed_pattern": pattern, "official_geometry":
            "Absolute root-to-pad XYZ <[20,20,10] mm, max(|q|)-min(|q|)<0.02, and both normalized gripper commands >0.8.",
            "active_side":side, "first_sampled_contact":first(contact), "first_closed_multifinger":acquired,
            "last_closed_multifinger":last(proxy), "first_both_open_after_proxy":facts(reopened),
            "first_active_raw_command_above_0p8_after_proxy":first((np.arange(len(states))>acquired) & (raw[:,j]>.8)) if acquired is not None else None,
            "open_position_pass_actions":int(sum(xyz & opened)), "open_orientation_pass_actions":int(sum(orientation & opened)),
            "all_sampled_goal_actions":int(sum(xyz & orientation & opened)), "terminal":facts(len(states)-1)}


def basket(initial, states, raw, applied, ep):
    roles = ep["scene_parameters"]
    object_side, basket_side = roles["{a}"], roles["{b}"]
    obj = pose(states, "object")[:, :3]
    shell = pose(states, "basket")
    # load_actors records these immediately after creation. rand_create_actor
    # defaults z=0.741, and create_actor.preprocess adds the realized table bias.
    # The measured reset pose is sampled later, after RoboTwin's stability pass.
    spawn_z = .741 + initial["scene_randomization"]["table_z_bias"]
    dz = np.column_stack([obj[:, 2] - spawn_z, shell[:, 2] - spawn_z])
    quat = shell[:, 3:] / np.linalg.norm(shell[:, 3:], axis=1, keepdims=True)
    w, x, y, z = quat.T
    up = 2 * (w*x + y*z)  # Local +y axis in world coordinates, dotted with world +z.
    separation = np.sum(np.abs(obj - shell[:, :3]), axis=1)
    table = [k for k in initial["scene_rigid_entities"] if k.rsplit("/", 1)[-1] == "table"]
    archive.check(len(table) == 1, "missing or ambiguous physical table identity")
    contact = np.array([archive.touches(s, "object/object", "object/basket") for s in states])
    table_touch = np.array([archive.touches(s, "object/object", table[0]) for s in states])
    other_five = (dz > .02).all(axis=1) & (up > .5) & contact & ~table_touch
    distance_ok = separation < .15
    all_observed = other_five & distance_ok
    _, obj_hold = finger_evidence(states, "object", object_side)
    _, basket_hold = finger_evidence(states, "basket", basket_side)
    start = first(obj_hold)
    steps = np.arange(len(states))
    opened = first((steps > start) & (applied[:, SIDES.index(object_side)] > .8)) if start is not None else None
    post = steps >= opened if opened is not None else np.zeros(len(states), dtype=bool)
    predicates = {
        "object_rise_over_20mm": dz[:, 0] > .02, "basket_rise_over_20mm": dz[:, 1] > .02,
        "basket_axis_z_over_0p5": up > .5, "center_L1_under_150mm": distance_ok,
        "payload_basket_contact": contact, "payload_without_table_contact": ~table_touch,
    }
    if np.any(all_observed):
        pattern = "all_six_conditions_sampled"
    elif np.any(post & other_five) and not np.any(distance_ok):
        pattern = "other_five_conditions_after_reopen_but_no_L1_below_150mm"
    elif opened is not None and not np.any(post & contact):
        pattern = "no_sampled_payload_basket_contact_after_reopen"
    elif np.any(post & contact) and not np.any(post & other_five):
        pattern = "post_reopen_contact_without_simultaneous_lift_upright_and_table_clearance"
    else:
        pattern = "unclassified"

    def facts(t):
        if t is None:
            return None
        return {"action":t, "object_basket_rise_mm":number(1000*dz[t]),"basket_axis_z":number(up[t]),
                "center_L1_mm":number(1000*separation[t]),"payload_basket_contact":bool(contact[t]),
                "payload_table_contact":bool(table_touch[t]), "raw_gripper_left_right":number(raw[t]),
                "applied_gripper_left_right":number(applied[t])}
    return {"observed_pattern":pattern,"object_side":object_side,"basket_side":basket_side,
            "spawn_height_m":number(spawn_z),"first_payload_closed_multifinger":start,
            "first_basket_closed_multifinger":first(basket_hold),"first_payload_reopen":facts(opened),
            "after_reopen_payload_basket_contact_actions":int(sum(contact&post)),
            "first_post_reopen_contact":facts(first(contact&post)), "last_post_reopen_contact":facts(last(contact&post)),
            "first_five_conditions_ignoring_distance": facts(first(other_five)),
            "post_reopen_five_conditions_ignoring_distance_actions": int(sum(post & other_five)),
            "five_conditions_ignoring_distance_actions": int(sum(other_five)),
            "closest_center_L1": facts(int(np.argmin(separation))),
            "sampled_condition_counts": {key:int(sum(mask)) for key, mask in predicates.items()},
            "all_sampled_goal_actions":int(sum(all_observed)),"terminal":facts(len(states)-1)}


def sample_span(mask):
    return {"actions":int(np.count_nonzero(mask)), "first_action":first(mask), "last_action":last(mask)}


def roll_pitch_degrees(q):
    # transforms3d.quat2euler defaults to static XYZ (SAPIEN stores wxyz).
    lengths = np.linalg.norm(q,axis=1,keepdims=True)
    archive.check(np.isfinite(lengths).all() and np.all(lengths>0), "invalid recorded can quaternion")
    w,x,y,z = (q/lengths).T
    cy = np.hypot(1-2*(y*y+z*z), 2*(x*y+w*z))
    roll = np.where(cy > 4*np.finfo(float).eps, np.arctan2(2*(w*x+y*z),1-2*(x*x+y*y)),
                    np.arctan2(2*(w*x-y*z),1-2*(x*x+z*z)))
    return np.degrees(roll), np.degrees(np.arctan2(2*(w*y-x*z),cy))


def move_can_pot(initial, states, raw, applied, ep):
    roles=ep["scene_parameters"]
    side=roles["{a}"]
    archive.check(side in SIDES and initial["actors"]["pot"]["name"]=="060_kitchenpot"
                  and initial["actors"]["can"]["name"]=="105_sauce-can","unexpected pot-placement actors")
    pot=pose(states,"pot")[:,:3]
    can=pose(states,"can")
    dx=(pot[:,0]-can[:,0]) * (1 if side=="left" else -1)
    dy=can[:,1]-pot[:,1]
    roll,pitch=roll_pitch_degrees(can[:,3:])
    xok=(dx>0)&(dx<.2); yok=np.abs(dy)<.035
    rok=np.abs(roll-90)<15; pok=np.abs(pitch)<15
    opened=(applied>.8).all(axis=1)
    xy=xok&yok; placed=xy&rok&pok; known=placed&opened
    finger,closed=finger_evidence(states,"can",side)
    if known.any(): pattern="all_recorded_placement_conditions_seen_pot_load_z_unknown"
    elif not finger.any() and not xy.any(): pattern="no_sampled_active_finger_can_contact_or_xy_match"
    elif not xok.any() and not yok.any(): pattern="neither_signed_x_nor_y_window_sampled"
    elif not yok.any(): pattern="signed_x_seen_but_y_window_never_sampled"
    elif not xok.any(): pattern="y_window_seen_but_signed_x_never_sampled"
    elif not xy.any(): pattern="x_and_y_windows_never_coincide"
    elif not placed.any(): pattern="xy_seen_without_simultaneously_valid_roll_and_pitch"
    else: pattern="placement_pose_seen_without_simultaneous_both_open"
    root_z=initial["state"]["objects"]["can"]["pose"][2]
    def facts(i):
        if i is None: return None
        return {"action":i,"signed_x_separation_mm":number(1000*dx[i]),"can_minus_pot_y_mm":number(1000*dy[i]),
                "x_lower_upper_y_boundary_margins_mm":number(1000*np.array([dx[i],.2-dx[i],.035-abs(dy[i])])),
                "can_roll_pitch_deg":number([roll[i],pitch[i]]),"can_z_mm":number(1000*can[i,2]),
                "current_pot_root_z_mm":number(1000*pot[i,2]),"raw_grippers_left_right":number(raw[i]),
                "applied_grippers_left_right":number(applied[i])}
    masks={"assigned_side_x_strictly_between_0_and_200mm":xok,"absolute_y_under_35mm":yok,
           "absolute_roll_minus_90_under_15deg":rok,"absolute_pitch_under_15deg":pok,"both_grippers_over_0p8":opened,
           "xy":xy,"xy_and_orientation":placed,"xy_and_both_open":xy&opened,"all_available_except_height":known}
    best=int(np.argmax(np.minimum(np.minimum(dx,.2-dx),.035-np.abs(dy))))
    return {"observed_pattern":pattern,"assigned_can_hand":side,"can_asset":roles["{B}"],"pot_asset":roles["{A}"],
            "official_geometry":"0 < assigned-side signed X < 200 mm, |Y| < 35 mm, |roll-90°| and |pitch| < 15°, can root Z <= pot load-time Z + 1 mm, both normalized gripper commands > 0.8.",
            "missing_observations":{"pot_load_time_z":"orig_z and the per-asset articulated model transform_matrix are absent from this telemetry."},
            "sampled_full_official_condition_actions":None,"sampled_conditions":{k:sample_span(v) for k,v in masks.items()},
            "assigned_finger_can_positive_manifold":sample_span(finger),"assigned_closed_multifinger_proxy":sample_span(closed),
            "settled_reset_can_z_mm":number(1000*root_z),"settled_reset_pot_z_mm":number(1000*initial["state"]["objects"]["pot"]["pose"][2]),
            "highest_can_rise_from_settled_reset_mm":number(1000*(can[:,2].max()-root_z)),
            "best_xy_margin":facts(best),"first_pose_ignoring_open_and_height":facts(first(placed)),
            "first_all_available":facts(first(known)),"terminal":facts(len(states)-1)}


def place_can_basket(initial, states, raw, applied, ep):
    roles=ep["scene_parameters"];side=roles["{a}"];other=SIDES[1-SIDES.index(side)]
    can_info,basket_info=(initial["actors"][k] for k in ("can","basket"))
    archive.check(can_info["name"]=="071_can" and basket_info["name"]=="110_basket",
                  "unexpected basket-placement actors")
    can=pose(states,"can")[:,:3]; shell=pose(states,"basket");delta=can-shell[:,:3]
    l1=np.abs(delta).sum(axis=1); near=l1<.15
    lengths=np.linalg.norm(shell[:,3:],axis=1,keepdims=True)
    archive.check(np.isfinite(lengths).all() and np.all(lengths>0),"invalid recorded basket quaternion")
    w,x,y,z=(shell[:,3:]/lengths).T
    axis=2*(w*x+y*z);upright=axis>.5
    table=[k for k in initial["scene_rigid_entities"] if k.rsplit("/",1)[-1]=="table"]
    bias=initial["scene_randomization"].get("table_z_bias")
    if bias is None or len(table)!=1:
        missing={}
        if bias is None: missing["load_time_rigid_height"]="missing realized table_z_bias"
        if len(table)!=1: missing["table_contact_body"]="missing or ambiguous recorded body identity"
        return {"observed_pattern":"missing_required_geometry_reference","missing_observations":missing,
                "minimum_center_L1_mm":number(1000*l1.min())}
    # Both rigid actors receive rand_create_actor's fixed Z before a physics step; create_actor adds the table bias.
    start_z=.741+bias
    dz=np.column_stack((can[:,2],shell[:,2]))-start_z
    can_up,basket_up=(dz>.02).T
    lifted=can_up&basket_up
    contact=np.array([archive.touches(s,can_info["body"],basket_info["body"]) for s in states])
    on_table=np.array([archive.touches(s,can_info["body"],table[0]) for s in states])
    finger,closed=finger_evidence(states,"can",side)
    basket_touch,basket_closed=finger_evidence(states,"basket",other)
    geometry=lifted&near&upright
    compatible=geometry&contact&~on_table
    if compatible.any(): pattern="all_geometry_and_recorded_contact_proxies_coincide"
    elif not finger.any() and not can_up.any(): pattern="no_sampled_assigned_finger_can_contact_or_can_rise"
    elif not can_up.any(): pattern="can_rise_never_over_20mm"
    elif not basket_up.any(): pattern="basket_rise_never_over_20mm"
    elif not lifted.any(): pattern="individual_rises_seen_but_never_at_same_action"
    elif not near.any(): pattern="co_lift_seen_but_center_L1_never_under_150mm"
    elif not geometry.any(): pattern="lift_upright_and_distance_never_coincide"
    elif not (geometry&contact).any(): pattern="geometry_seen_without_sampled_can_basket_contact_at_same_action"
    else: pattern="geometry_and_basket_contact_seen_only_with_sampled_table_contact"
    masks={"can_rise_over_20mm":can_up,"basket_rise_over_20mm":basket_up,"both_rises":lifted,"basket_local_y_world_z_over_0p5":upright,
           "center_L1_under_150mm":near,"positive_can_basket_manifold":contact,"positive_can_table_manifold":on_table,
           "all_four_geometry_conditions":geometry,"all_recorded_proxies":compatible}
    def facts(i):
        if i is None:return None
        return {"action":i,"can_basket_rises_mm":number(1000*dz[i]),"can_minus_basket_xyz_mm":number(1000*delta[i]),
                "center_L1_mm":number(1000*l1[i]),"basket_axis_z":number(axis[i]),
                "positive_can_basket_manifold":bool(contact[i]),"positive_can_table_manifold":bool(on_table[i]),
                "raw_grippers_left_right":number(raw[i]),"applied_grippers_left_right":number(applied[i])}
    return {"observed_pattern":pattern,"assigned_can_hand":side,"opposite_basket_hand":other,
            "can_asset":roles["{A}"],"basket_asset":roles["{B}"],
            "official_geometry":"Each root rises strictly >20 mm from creation, basket local +Y world Z >0.5, world center L1 <150 mm, can contacts basket and does not contact table.",
            "missing_observations":{"zero_point_contact_manifolds":"The official actor-name contact test accepts any manifold; the archive stores only manifolds with positive point counts."},
            "derived_can_and_basket_load_z_mm":number(1000*start_z),
            "settled_reset_can_basket_z_mm":number([1000*initial["state"]["objects"][k]["pose"][2] for k in ("can","basket")]),
            "sampled_conditions":{k:sample_span(v) for k,v in masks.items()},
            "assigned_finger_can_positive_manifold":sample_span(finger),"assigned_closed_multifinger_proxy":sample_span(closed),
            "opposite_finger_basket_positive_manifold":sample_span(basket_touch),"opposite_closed_multifinger_proxy":sample_span(basket_closed),
            "minimum_center_L1_mm":number(1000*l1.min()),"closest_centers":facts(int(np.argmin(l1))),
            "first_co_lift":facts(first(lifted)),"first_all_recorded_proxies":facts(first(compatible)),"terminal":facts(len(states)-1)}


def stack_blocks_three(initial, states, raw, applied, ep):
    fields = ("block1", "block2", "block3")
    actors = initial["actors"]
    archive.check(all(actors[field]["name"] == "box" for field in fields), "unexpected stacking actors")
    positions = np.stack([pose(states, field)[:, :3] for field in fields], axis=1)
    offsets = np.diff(positions, axis=1) - [0, 0, .05]
    tolerance = np.array([.025, .025, .012])
    axes_ok = np.abs(offsets) < tolerance
    pair_ok = axes_ok.all(axis=2)
    simultaneous = pair_ok.all(axis=1)
    opened = (applied > .8).all(axis=1)
    compatible = simultaneous & opened
    pairs = ("lower_block1_block2", "upper_block2_block3")
    never = [name for i, name in enumerate(pairs) if not pair_ok[:, i].any()]
    if compatible.any():
        pattern = "official_stack_predicates_sampled"
    elif len(never) == len(pairs):
        pattern = "neither_pair_geometry_sampled"
    elif never:
        pattern = f"{never[0]}_geometry_never_sampled"
    elif not simultaneous.any():
        pattern = "pair_geometries_sampled_only_at_different_actions"
    else:
        pattern = "simultaneous_stack_geometry_without_both_grippers_open"

    pair_measurements = {}
    for i, label in enumerate(pairs):
        lower_body, upper_body = (actors[field]["body"] for field in fields[i:i + 2])
        positive = np.array([archive.touches(s, lower_body, upper_body) for s in states])
        closest = int(np.argmin(np.max(np.abs(offsets[:, i]) / tolerance, axis=1)))
        pair_measurements[label] = {
            "geometry": sample_span(pair_ok[:, i]),
            "axes_within_tolerance": {axis: sample_span(axes_ok[:, i, j]) for j, axis in enumerate("xyz")},
            "positive_pair_manifold": sample_span(positive),
            "geometry_and_positive_pair_manifold": sample_span(pair_ok[:, i] & positive),
            "closest_geometry_action": closest,
            "closest_xyz_error_mm": number(1000 * offsets[closest, i]),
        }

    return {
        "observed_pattern": pattern,
        "official_geometry": "Both upper roots must be offset from the preceding lower root by [0,0,50] mm within strict XYZ errors [25,25,12] mm. Both gripper commands must exceed 0.8.",
        "sampled_pairs": pair_measurements,
        "pairs_with_no_sampled_geometry": never,
        "simultaneous_pair_geometry": sample_span(simultaneous),
        "both_applied_grippers_open": sample_span(opened),
        "all_sampled_goal_conditions": sample_span(compatible),
        "terminal": {"action": len(states) - 1, "pair_xyz_errors_mm": number(1000 * offsets[-1]),
                     "pair_geometry_pass": pair_ok[-1].tolist(), "both_applied_grippers_open": bool(opened[-1]),
                     "raw_gripper_left_right": number(raw[-1]), "applied_gripper_left_right": number(applied[-1])},
        "missing_observations": CONTACT_LIMITS,
    }


def put_bottles_dustbin(initial, states, raw, applied, ep):
    fields = ("bottles[0]", "bottles[1]", "bottles[2]")
    actors = initial["actors"]
    archive.check(all(actors[field]["name"] == "114_bottle" for field in fields)
                  and actors["dustbin"]["name"] == "011_dustbin", "unexpected dustbin actors")
    positions = np.stack([pose(states, field)[:, :3] for field in fields], axis=1)
    xy_margin = [.221, .325] - np.abs(positions[:, :, :2] - [-.45, 0])
    z = positions[:, :, 2]
    margins = np.concatenate((xy_margin, (z - .2)[:, :, None], (.7 - z)[:, :, None]), axis=2)
    conditions = margins > 0
    inside = conditions.all(axis=2)
    simultaneous = inside.all(axis=1)
    never = [field for i, field in enumerate(fields) if not inside[:, i].any()]
    if simultaneous.any():
        pattern = "all_three_bottles_sampled_in_scoring_region_together"
    elif never:
        pattern = f"scoring_region_never_sampled_for_{len(never)}_bottles"
    else:
        pattern = "all_three_bottles_sampled_in_region_but_not_simultaneously"

    names = ("x_band", "y_band", "above_z_minimum", "below_z_maximum")
    bottles = {}
    asset_keys = ("{A}", "{B}", "{C}")
    for i, (field, asset_key) in enumerate(zip(fields, asset_keys)):
        body = actors[field]["body"]
        contact = np.array([archive.touches(s, body, actors["dustbin"]["body"]) for s in states])
        closest = int(np.argmax(np.min(margins[:, i], axis=1)))
        hand_contacts = {}
        for side in SIDES:
            finger, closed = finger_evidence(states, field, side)
            hand_contacts[side] = {"positive_finger_manifold": sample_span(finger),
                                   "closed_multifinger_proxy": sample_span(closed)}
        bottles[field] = {
            "asset": ep["scene_parameters"][asset_key],
            "scoring_region": sample_span(inside[:, i]),
            "sampled_coordinate_conditions": {name: sample_span(conditions[:, i, j]) for j, name in enumerate(names)},
            "closest_scoring_region_action": closest,
            "position_at_closest_action_mm": number(1000 * positions[closest, i]),
            "signed_boundary_margins_at_closest_action_mm": number(1000 * margins[closest, i]),
            "positive_dustbin_manifold": sample_span(contact),
            "hands": hand_contacts,
        }

    occupancy = inside.sum(axis=1)
    best = int(np.argmax(occupancy))
    return {
        "observed_pattern": pattern,
        "official_geometry": "All three roots must simultaneously satisfy |x+450| < 221 mm, |y| < 325 mm, and 200 < z < 700 mm in world coordinates.",
        "bottles": bottles,
        "bottles_with_no_sampled_region_entry": never,
        "bottles_seen_in_region_but_outside_at_terminal": [field for i, field in enumerate(fields)
                                                          if inside[:, i].any() and not inside[-1, i]],
        "all_sampled_goal_conditions": sample_span(simultaneous),
        "best_occupancy": {"action": best, "bottles_in_region": int(occupancy[best])},
        "terminal": {"action": len(states) - 1, "bottle_positions_mm": number(1000 * positions[-1]),
                     "in_scoring_region": inside[-1].tolist()},
        "missing_observations": CONTACT_LIMITS,
    }


def place_object_scale(initial, states, raw, applied, ep):
    roles = ep["scene_parameters"]
    side = roles["{a}"]
    hand = SIDES.index(side)
    actors = initial["actors"]
    archive.check(actors["scale"]["name"] == "072_electronicscale"
                  and roles["{B}"].split("/")[0] == actors["object"]["name"], "unexpected scale-placement actors")
    obj = pose(states, "object")[:, :3]
    scale_points = np.asarray([archive.functional(initial, s, "scale", 0) for s in states])
    relative = obj - scale_points
    radial = np.linalg.norm(relative[:, :2], axis=1)
    near = radial < .035
    high = relative[:, 2] > -.01
    opened = applied[:, hand] > .8
    geometry = near & high
    compatible = geometry & opened
    finger, closed = finger_evidence(states, "object", side)
    scale_contact = np.array([archive.touches(s, actors["object"]["body"], actors["scale"]["body"]) for s in states])
    picked = first(closed)
    post_pick_open = (np.arange(len(states)) > picked) & opened if picked is not None else np.zeros(len(states), dtype=bool)
    if compatible.any():
        pattern = "all_sampled_scale_goal_conditions"
    elif not near.any():
        pattern = "object_xy_distance_never_sampled_below_35mm"
    elif not high.any():
        pattern = "object_height_condition_never_sampled"
    elif not geometry.any():
        pattern = "xy_and_height_conditions_sampled_only_at_different_actions"
    else:
        pattern = "scoring_geometry_without_assigned_open_gripper"

    def facts(t):
        if t is None:
            return None
        return {"action": t, "object_root_minus_scale_point0_mm": number(1000 * relative[t]),
                "xy_distance_mm": number(1000 * radial[t]), "assigned_gripper_open": bool(opened[t]),
                "positive_object_scale_manifold": bool(scale_contact[t]),
                "raw_gripper_left_right": number(raw[t]), "applied_gripper_left_right": number(applied[t])}

    return {
        "observed_pattern": pattern,
        "official_geometry": "Object root XY Euclidean distance to scale functional point 0 <35 mm, object root Z > scale point Z minus 10 mm, and assigned gripper command >0.8.",
        "assigned_hand": side, "scale_asset": roles["{A}"], "object_asset": roles["{B}"],
        "positive_assigned_finger_manifold": sample_span(finger), "closed_multifinger_proxy": sample_span(closed),
        "positive_object_scale_manifold": sample_span(scale_contact),
        "xy_distance_condition": sample_span(near), "height_condition": sample_span(high),
        "simultaneous_geometry": sample_span(geometry), "assigned_gripper_open": sample_span(opened),
        "all_sampled_goal_conditions": sample_span(compatible),
        "closest_xy": facts(int(np.argmin(radial))), "first_geometry": facts(first(geometry)),
        "first_assigned_open_after_proxy": facts(first(post_pick_open)), "terminal": facts(len(states) - 1),
        "missing_observations": CONTACT_LIMITS,
    }


def handover_mic(initial, states, raw, applied, ep):
    roles = ep["scene_parameters"]
    donor, receiver = roles["{a}"], roles["{b}"]
    actor = initial["actors"]["microphone"]
    archive.check({donor, receiver} == set(SIDES) and actor["name"] == "018_microphone" and
                  donor == ("right" if initial["state"]["objects"]["microphone"]["pose"][0] > 0 else "left"),
                  "unexpected microphone handover actors or arm assignments")
    points = np.asarray([archive.functional(initial, s, "microphone", 0) for s in states])
    on_receiver_side = points[:, 0] > 0 if receiver == "right" else points[:, 0] < 0
    high = points[:, 2] > .92
    geometry = on_receiver_side & high
    receiver_closed = applied[:, SIDES.index(receiver)] < .2
    donor_open = applied[:, SIDES.index(donor)] > .8

    fingers, proxies = {}, {}
    for side in SIDES:
        gripper = initial["grippers"][side]
        labels = set(gripper["driven_contact_bodies"]) | set(gripper["fixed_contact_bodies"])
        fingers[side] = np.asarray([any(row[2] > 0 and actor["body"] in row[:2] and labels.intersection(row[:2])
                                      for row in state["contacts"]) for state in states])
        proxies[side] = np.asarray([archive.proxy(state, side, "microphone") for state in states])
    contact = fingers[donor] | fingers[receiver]
    geometry_and_contact = geometry & contact
    compatible = geometry_and_contact & receiver_closed & donor_open
    if compatible.any():
        pattern = "all_sampled_microphone_handover_conditions"
    elif not contact.any():
        pattern = "no_sampled_gripper_microphone_contact"
    elif not geometry.any():
        pattern = "receiver_side_and_height_not_sampled_together"
    elif not geometry_and_contact.any():
        pattern = "scoring_geometry_without_sampled_gripper_contact"
    elif not (geometry_and_contact & receiver_closed).any():
        pattern = "receiver_close_not_sampled_during_geometry_and_contact"
    elif not (geometry_and_contact & donor_open).any():
        pattern = "donor_open_not_sampled_during_geometry_and_contact"
    else:
        pattern = "handover_gripper_commands_not_simultaneous_during_geometry_and_contact"

    def facts(t):
        if t is None:
            return None
        return {"action": t, "microphone_point0_xyz_mm": number(1000 * points[t]),
                "on_receiver_side": bool(on_receiver_side[t]), "above_height_threshold": bool(high[t]),
                "positive_donor_contact": bool(fingers[donor][t]), "positive_receiver_contact": bool(fingers[receiver][t]),
                "raw_gripper_left_right": number(raw[t]), "applied_gripper_left_right": number(applied[t])}

    donor_proxy = first(proxies[donor])
    post_donor_proxy_open = ((np.arange(len(states)) > donor_proxy) & donor_open
                             if donor_proxy is not None else np.zeros(len(states), dtype=bool))
    return {
        "observed_pattern": pattern,
        "official_geometry": "Microphone functional point 0 must be on the receiving side of world X=0 and above 920 mm. The receiver command must be <0.2, donor command >0.8, and any registered gripper must report a contact point with the microphone.",
        "donor": donor, "receiver": receiver, "microphone_asset": roles["{A}"],
        "positive_contact_by_side": {side: sample_span(fingers[side]) for side in SIDES},
        "closed_multifinger_proxy_by_side": {side: sample_span(proxies[side]) for side in SIDES},
        "simultaneous_two_hand_contact": sample_span(fingers[donor] & fingers[receiver]),
        "on_receiver_side": sample_span(on_receiver_side), "above_height_threshold": sample_span(high),
        "receiver_gripper_closed": sample_span(receiver_closed), "donor_gripper_open": sample_span(donor_open),
        "geometry_with_any_gripper_contact": sample_span(geometry_and_contact),
        "geometry_contact_and_receiver_closed": sample_span(geometry_and_contact & receiver_closed),
        "geometry_contact_and_donor_open": sample_span(geometry_and_contact & donor_open),
        "all_sampled_goal_conditions": sample_span(compatible), "first_receiver_contact": facts(first(fingers[receiver])),
        "first_donor_open_after_proxy": facts(first(post_donor_proxy_open)), "terminal": facts(len(states) - 1),
        "missing_observations": CONTACT_LIMITS,
    }


def place_fan(initial, states, raw, applied, ep):
    actors = initial["actors"]
    archive.check(actors["fan"]["name"] == "099_fan" and actors["pad"]["name"] == "box", "unexpected fan placement actors")
    fan = pose(states, "fan")
    pad = pose(states, "pad")[:, :3]
    relative = fan[:, :3] - pad
    q = fan[:, 3:] * np.where(fan[:, 3] < 0, -1, 1)[:, None]
    rotation_error = np.abs(q - [.707, .707, 0, 0])
    oriented = (rotation_error < .05).all(axis=1)
    opened = (applied > .8).all(axis=1)
    orientation_and_open = oriented & opened
    near_live_pad = (np.abs(relative) < .04).all(axis=1)
    proxy_compatible = orientation_and_open & near_live_pad
    side = ep["scene_parameters"]["{a}"]
    finger, closed = finger_evidence(states, "fan", side)
    fan_contact = np.array([archive.touches(s, actors["fan"]["body"], actors["pad"]["body"]) for s in states])
    if not oriented.any():
        pattern = "official_fan_orientation_never_sampled"
    elif not orientation_and_open.any():
        pattern = "fan_orientation_sampled_without_both_grippers_open"
    elif proxy_compatible.any():
        pattern = "orientation_and_open_sampled_with_live_pad_position_proxy"
    else:
        pattern = "orientation_and_open_sampled_without_live_pad_position_proxy"

    def facts(t):
        if t is None:
            return None
        return {"action": t, "fan_minus_live_pad_xyz_mm": number(1000 * relative[t]),
                "fan_quaternion_component_errors_wxyz": number(rotation_error[t]),
                "orientation_pass": bool(oriented[t]), "both_grippers_open": bool(opened[t]),
                "live_pad_position_proxy_pass": bool(near_live_pad[t]),
                "positive_fan_pad_manifold": bool(fan_contact[t]),
                "raw_gripper_left_right": number(raw[t]), "applied_gripper_left_right": number(applied[t])}

    return {
        "observed_pattern": pattern,
        "official_geometry": "Sign-canonicalized fan wxyz differs from [0.707,0.707,0,0] by <0.05 in each component. Both gripper commands must exceed 0.8 and fan root XYZ must differ from the cached load-time target by <40 mm per axis.",
        "assigned_hand": side, "fan_asset": ep["scene_parameters"]["{A}"],
        "official_orientation": sample_span(oriented), "both_applied_grippers_open": sample_span(opened),
        "official_orientation_and_open_conditions": sample_span(orientation_and_open),
        "live_pad_position_proxy": sample_span(near_live_pad),
        "orientation_open_and_live_pad_position_proxy": sample_span(proxy_compatible),
        "positive_assigned_finger_manifold": sample_span(finger), "closed_multifinger_proxy": sample_span(closed),
        "positive_fan_pad_manifold": sample_span(fan_contact),
        "maximum_live_pad_displacement_from_reset_mm": number(1000 * np.linalg.norm(
            pad - initial["state"]["objects"]["pad"]["pose"][:3], axis=1).max()),
        "closest_rotation": facts(int(np.argmin(rotation_error.max(axis=1)))),
        "first_orientation_and_open": facts(first(orientation_and_open)), "terminal": facts(len(states) - 1),
        "missing_observations": {**CONTACT_LIMITS, **FAN_TARGET_LIMIT},
    }


def stamp_seal(initial, states, raw, applied, ep):
    actors = initial["actors"]
    archive.check(actors["seal"]["name"] == "100_seal" and actors["target"]["name"] == "box", "unexpected seal actors")
    offset = pose(states, "seal")[:, :2] - pose(states, "target")[:, :2]
    axes_ok = np.abs(offset) < .01
    placed = axes_ok.all(axis=1)
    opened = (applied > .8).all(axis=1)
    compatible = placed & opened
    side = ep["scene_parameters"]["{a}"]
    finger, closed = finger_evidence(states, "seal", side)
    if compatible.any():
        pattern = "all_sampled_seal_goal_conditions"
    elif not placed.any():
        pattern = "seal_root_never_sampled_within_target_xy_window"
    else:
        pattern = "target_xy_sampled_without_both_grippers_open"

    def facts(t):
        if t is None:
            return None
        return {"action": t, "seal_minus_visual_target_xy_mm": number(1000 * offset[t]),
                "xy_condition_pass": bool(placed[t]), "both_grippers_open": bool(opened[t]),
                "raw_gripper_left_right": number(raw[t]), "applied_gripper_left_right": number(applied[t])}

    return {
        "observed_pattern": pattern,
        "official_geometry": "Seal root XY differs from the live visual target by <10 mm per axis and both gripper commands exceed 0.8. The score tests placement and release.",
        "assigned_hand": side, "seal_asset": ep["scene_parameters"]["{A}"],
        "positive_assigned_finger_manifold": sample_span(finger), "closed_multifinger_proxy": sample_span(closed),
        "target_x_condition": sample_span(axes_ok[:, 0]), "target_y_condition": sample_span(axes_ok[:, 1]),
        "target_xy_condition": sample_span(placed), "both_applied_grippers_open": sample_span(opened),
        "all_sampled_goal_conditions": sample_span(compatible),
        "closest_xy": facts(int(np.argmin(np.max(np.abs(offset), axis=1)))),
        "first_target_xy": facts(first(placed)), "terminal": facts(len(states) - 1),
        "missing_observations": {**CONTACT_LIMITS, **SEAL_IMPRINT_LIMIT},
    }


def place_a2b_left(initial, states, raw, applied, ep):
    return place_a2b(initial, states, raw, applied, ep, "left")


def place_a2b_right(initial, states, raw, applied, ep):
    return place_a2b(initial, states, raw, applied, ep, "right")


def place_a2b(initial, states, raw, applied, ep, goal_side):
    roles = ep["scene_parameters"]
    actors = initial["actors"]
    archive.check(actors["object"]["name"] == roles["{A}"].split("/")[0]
                  and actors["target_object"]["name"] == roles["{B}"].split("/")[0],
                  "unexpected A-to-B actor identities")
    target_xy = pose(states, "target_object")[:, :2]
    offset = pose(states, "object")[:, :2] - target_xy
    distance = np.linalg.norm(offset, axis=1)
    distance_ok = (distance > .08) & (distance < .2)
    side_margin = -offset[:, 0] if goal_side == "left" else offset[:, 0]
    on_goal_side = side_margin > 0
    y_aligned = np.abs(offset[:, 1]) < .05
    placed = distance_ok & on_goal_side & y_aligned
    opened = (applied > .8).all(axis=1)
    compatible = placed & opened
    finger, closed = finger_evidence(states, "object", roles["{a}"])
    if compatible.any():
        pattern = f"all_sampled_a2b_{goal_side}_goal_conditions"
    elif placed.any():
        pattern = "relative_geometry_without_both_grippers_open"
    elif not on_goal_side.any():
        pattern = f"object_never_sampled_{goal_side}_of_target"
    elif not distance_ok.any():
        pattern = "radial_distance_window_never_sampled"
    elif not y_aligned.any():
        pattern = "y_alignment_window_never_sampled"
    else:
        pattern = "relative_position_conditions_sampled_only_at_different_actions"

    def facts(t):
        if t is None:
            return None
        return {"action": t, "object_minus_target_xy_mm": number(1000 * offset[t]),
                "radial_distance_mm": number(1000 * distance[t]), "relative_geometry_pass": bool(placed[t]),
                "both_grippers_open": bool(opened[t]), "applied_gripper_left_right": number(applied[t])}

    margin = np.minimum.reduce([distance - .08, .2 - distance, side_margin, .05 - np.abs(offset[:, 1])])
    target_reset_xy = initial["state"]["objects"]["target_object"]["pose"][:2]
    x_relation = "less than" if goal_side == "left" else "greater than"
    return {
        "observed_pattern": pattern,
        "official_geometry": f"Object-to-target XY distance must be strictly between 80 and 200 mm, object world X {x_relation} target X, absolute Y difference <50 mm, and both gripper commands >0.8.",
        "assigned_hand": roles["{a}"], "object_asset": roles["{A}"], "target_asset": roles["{B}"],
        "positive_assigned_finger_manifold": sample_span(finger), "closed_multifinger_proxy": sample_span(closed),
        "radial_distance_condition": sample_span(distance_ok), f"object_{goal_side}_of_target": sample_span(on_goal_side),
        "y_alignment_condition": sample_span(y_aligned), "simultaneous_relative_geometry": sample_span(placed),
        "both_applied_grippers_open": sample_span(opened), "all_sampled_goal_conditions": sample_span(compatible),
        "best_relative_geometry": facts(int(np.argmax(margin))), "first_relative_geometry": facts(first(placed)),
        "max_target_displacement_xy_from_reset_mm": number(1000 * np.linalg.norm(target_xy - target_reset_xy, axis=1).max()),
        "terminal": facts(len(states) - 1), "missing_observations": CONTACT_LIMITS,
    }


def stack_bowls_three(initial, states, raw, applied, ep):
    fields = ("bowl1", "bowl2", "bowl3")
    actors = initial["actors"]
    archive.check(ep["scene_parameters"]["{A}"] == "002_bowl/base3" and
                  all(actors[field]["name"] == "002_bowl" for field in fields), "unexpected stacking bowl actors")
    points = np.stack([pose(states, field)[:, :3] for field in fields], axis=1)
    order = np.argsort(points[:, :, 2], axis=1, kind="stable")
    ranked = np.take_along_axis(points, order[:, :, None], axis=1)
    offsets = np.diff(ranked[:, :, :2], axis=1)
    pair_xy = (np.abs(offsets) < .04).all(axis=2)
    bias = initial["scene_randomization"]["table_z_bias"]
    archive.check(archive.atlas.is_number(bias), "invalid recorded table height bias")
    target_heights = np.array([.74, .77, .81]) + bias
    height_error = ranked[:, :, 2] - target_heights
    upper_bounds = height_error < .02
    both_pairs = pair_xy.all(axis=1)
    heights = upper_bounds.all(axis=1)
    geometry = both_pairs & heights
    opened = (applied > .8).all(axis=1)
    compatible = geometry & opened
    if compatible.any():
        pattern = "all_sampled_ranked_bowl_goal_conditions"
    elif geometry.any():
        pattern = "ranked_bowl_geometry_without_both_grippers_open"
    elif not pair_xy[:, 0].any():
        pattern = "lower_rank_pair_xy_alignment_never_sampled"
    elif not pair_xy[:, 1].any():
        pattern = "upper_rank_pair_xy_alignment_never_sampled"
    elif not both_pairs.any():
        pattern = "rank_pair_xy_alignments_sampled_only_at_different_actions"
    else:
        pattern = "rank_pair_xy_alignment_without_simultaneous_height_bounds"

    bodies = [actors[field]["body"] for field in fields]
    pair_contact = np.asarray([[archive.touches(state, bodies[low], bodies[high])
                                for low, high in zip(ranks[:-1], ranks[1:])] for state, ranks in zip(states, order)])

    def facts(t):
        if t is None:
            return None
        return {"action": t, "actors_in_ascending_z_order": [fields[i] for i in order[t]],
                "ranked_root_z_mm": number(1000 * ranked[t, :, 2]),
                "rank_pair_xy_offsets_mm": number(1000 * offsets[t]),
                "rank_pair_xy_passes": pair_xy[t].tolist(), "rank_height_bound_passes": upper_bounds[t].tolist(),
                "both_grippers_open": bool(opened[t]), "applied_gripper_left_right": number(applied[t])}

    margin = np.minimum(.04 - np.max(np.abs(offsets), axis=(1, 2)), .02 - np.max(height_error, axis=1))
    return {
        "observed_pattern": pattern,
        "official_geometry": "Sort current roots by ascending Z. Both adjacent-ranked root XY differences must be <40 mm per axis. Each sorted root Z must be below its respective upper bound [760,790,830] mm plus realized table height bias. Both gripper commands must exceed 0.8.",
        "bowl_asset": ep["scene_parameters"]["{A}"], "rank_height_upper_bounds_mm": number(1000 * (target_heights + .02)),
        "lower_rank_pair_xy": sample_span(pair_xy[:, 0]), "upper_rank_pair_xy": sample_span(pair_xy[:, 1]),
        "both_rank_pairs_xy": sample_span(both_pairs), "all_rank_height_upper_bounds": sample_span(heights),
        "simultaneous_rank_geometry": sample_span(geometry), "both_applied_grippers_open": sample_span(opened),
        "positive_lower_rank_pair_manifold": sample_span(pair_contact[:, 0]),
        "positive_upper_rank_pair_manifold": sample_span(pair_contact[:, 1]),
        "all_sampled_goal_conditions": sample_span(compatible), "best_rank_geometry": facts(int(np.argmax(margin))),
        "first_rank_geometry": facts(first(geometry)), "terminal": facts(len(states) - 1),
        "missing_observations": CONTACT_LIMITS,
    }


def place_bread_basket(initial, states, raw, applied, ep):
    roles = ep["scene_parameters"]
    actors = initial["actors"]
    asset_keys = ("{B}", "{C}") if "{C}" in roles else ("{B}",)
    fields = tuple(f"bread[{i}]" for i in range(len(asset_keys)))
    archive.check(actors["breadbasket"]["name"] == "076_breadbasket" and
                  set(fields) == {field for field in actors if field.startswith("bread[")} and
                  all(actors[field]["name"] == "075_bread" for field in fields), "unexpected bread basket actors")
    bias = initial["scene_randomization"]["table_z_bias"]
    archive.check(archive.atlas.is_number(bias), "invalid recorded table height bias")
    minimum_z = .73 + bias
    points = np.stack([pose(states, field)[:, :3] for field in fields], axis=1)
    basket_origin = pose(states, "breadbasket")[:, :3]
    offsets = points[:, :, :2] - basket_origin[:, None, :2]
    xy_margins = .05 - np.abs(offsets)
    z_margin = points[:, :, 2] - minimum_z
    xy = (xy_margins > 0).all(axis=2)
    high = z_margin > 0
    in_region = xy & high
    simultaneous = in_region.all(axis=1)
    opened = (applied > .8).all(axis=1)
    compatible = simultaneous & opened
    never = [field for i, field in enumerate(fields) if not in_region[:, i].any()]
    if compatible.any():
        pattern = "all_sampled_bread_basket_goal_conditions"
    elif never:
        pattern = "at_least_one_bread_never_sampled_in_scoring_geometry"
    elif not simultaneous.any():
        pattern = "bread_geometries_sampled_only_at_different_actions"
    else:
        pattern = "simultaneous_bread_geometry_without_both_grippers_open"

    bread = {}
    for i, (field, asset_key) in enumerate(zip(fields, asset_keys)):
        positive = np.array([archive.touches(s, actors[field]["body"], actors["breadbasket"]["body"]) for s in states])
        margins = np.minimum(xy_margins[:, i].min(axis=1), z_margin[:, i])
        closest = int(np.argmax(margins))
        bread[field] = {
            "asset": roles[asset_key], "xy_condition": sample_span(xy[:, i]), "height_condition": sample_span(high[:, i]),
            "scoring_geometry": sample_span(in_region[:, i]), "positive_bread_basket_manifold": sample_span(positive),
            "closest_geometry": {"action": closest, "bread_minus_basket_xy_mm": number(1000 * offsets[closest, i]),
                                 "bread_root_z_mm": number(1000 * points[closest, i, 2])},
        }

    return {
        "observed_pattern": pattern,
        "official_geometry": "Every spawned bread root must be within <50 mm on each XY axis of the live basket root and above 730 mm plus realized table height bias. Both gripper commands must exceed 0.8.",
        "basket_asset": roles["{A}"], "recorded_arm_role": roles["{a}"],
        "bread_count": len(fields), "bread_root_z_threshold_mm": number(1000 * minimum_z), "bread": bread,
        "bread_with_no_sampled_scoring_geometry": never,
        "simultaneous_bread_geometry": sample_span(simultaneous),
        "both_applied_grippers_open": sample_span(opened), "all_sampled_goal_conditions": sample_span(compatible),
        "maximum_bread_in_scoring_geometry_at_one_action": int(in_region.sum(axis=1).max()),
        "terminal": {"action": len(states) - 1, "bread_minus_basket_xy_mm": number(1000 * offsets[-1]),
                     "bread_root_z_mm": number(1000 * points[-1, :, 2]), "bread_in_scoring_geometry": in_region[-1].tolist(),
                     "both_grippers_open": bool(opened[-1]), "applied_gripper_left_right": number(applied[-1])},
        "missing_observations": CONTACT_LIMITS,
    }


def placement_observations(offset, z_tolerance, released, *, xy_tolerance=(.03, .03)):
    margins = [*xy_tolerance, z_tolerance] - np.abs(offset)
    axes_ok = margins > 0
    xy = axes_ok[:, :2].all(axis=1)
    z = axes_ok[:, 2]
    geometry = xy & z
    compatible = geometry & released
    if compatible.any():
        pattern = "all_sampled_placement_goal_conditions"
    elif geometry.any():
        pattern = "placement_geometry_without_required_gripper_open"
    elif not xy.any():
        pattern = "placement_xy_window_never_sampled"
    elif not z.any():
        pattern = "placement_height_window_never_sampled"
    else:
        pattern = "placement_xy_and_height_sampled_only_at_different_actions"
    closest = int(np.argmax(margins.min(axis=1)))
    return {
        "observed_pattern": pattern,
        "axes_within_tolerance": {axis: sample_span(axes_ok[:, i]) for i, axis in enumerate("xyz")},
        "xy_condition": sample_span(xy), "height_condition": sample_span(z), "simultaneous_geometry": sample_span(geometry),
        "required_grippers_open": sample_span(released), "all_sampled_goal_conditions": sample_span(compatible),
        "closest_geometry": {"action": closest, "xyz_error_mm": number(1000 * offset[closest]),
                             "required_grippers_open": bool(released[closest])},
    }


def handover_block(initial, states, raw, applied, ep):
    actors = initial["actors"]
    archive.check(actors["box"]["name"] == "box" and actors["target_box"]["name"] == "target_box",
                  "unexpected handover block actors")
    missing = {}
    for field, point in (("box", 0), ("target_box", 1)):
        config = actors[field].get("local_reference_data", {})
        matrix = config.get("functional_matrix")
        if not isinstance(matrix, list) or len(matrix) <= point or "scale" not in config:
            missing[f"{field}_functional_point_{point}"] = "The archived actor reference does not contain the scorer point and scale."
    if missing:
        return {"observed_pattern": "scorer_functional_reference_missing", "missing_observations": {**CONTACT_LIMITS, **missing}}

    block = np.asarray([archive.functional(initial, s, "box", 0) for s in states])
    target = np.asarray([archive.functional(initial, s, "target_box", 1) for s in states])
    offset = block - target
    right_open = applied[:, 1] > .8
    hands = {}
    contacts = {}
    for side in SIDES:
        finger, closed = finger_evidence(states, "box", side)
        contacts[side] = finger
        hands[side] = {"positive_finger_manifold": sample_span(finger), "closed_multifinger_proxy": sample_span(closed)}
    target_contact = np.array([archive.touches(s, actors["box"]["body"], actors["target_box"]["body"]) for s in states])

    return {
        **placement_observations(offset, .01, right_open),
        "official_geometry": "The world translation of box functional point 0 must be within strict XYZ errors [30,30,10] mm of target box functional point 1, and the right gripper command must exceed 0.8.",
        "hands": hands,
        "simultaneous_positive_two_hand_manifolds": sample_span(contacts["left"] & contacts["right"]),
        "positive_box_target_manifold": sample_span(target_contact),
        "terminal": {"action": len(states) - 1, "box_point0_minus_target_point1_xyz_mm": number(1000 * offset[-1]),
                     "right_applied_gripper_open": bool(right_open[-1]),
                     "raw_gripper_left_right": number(raw[-1]), "applied_gripper_left_right": number(applied[-1])},
        "missing_observations": CONTACT_LIMITS,
    }


def move_pillbottle_pad(initial, states, raw, applied, ep):
    roles = ep["scene_parameters"]
    actors = initial["actors"]
    archive.check(actors["pillbottle"]["name"] == "080_pillbottle" and actors["pad"]["name"] == "box",
                  "unexpected pill bottle or pad actors")
    bias = initial["scene_randomization"].get("table_z_bias")
    if not archive.atlas.is_number(bias):
        return {"observed_pattern": "scorer_table_height_bias_missing",
                "missing_observations": {**CONTACT_LIMITS, "table_z_bias": "The realized table height bias is absent from reset telemetry."}}
    bottle = pose(states, "pillbottle")[:, :3]
    reference = pose(states, "pad")[:, :3].copy()
    reference[:, 2] = .741 + bias
    offset = bottle - reference
    opened = (applied > .8).all(axis=1)
    side = roles["{a}"]
    finger, closed = finger_evidence(states, "pillbottle", side)
    pad_contact = np.array([archive.touches(s, actors["pillbottle"]["body"], actors["pad"]["body"]) for s in states])

    return {
        **placement_observations(offset, .005, opened),
        "official_geometry": "Pill bottle root XY must be within <30 mm per axis of the live pad root, bottle root Z must differ from 741 mm plus realized table height bias by <5 mm, and both gripper commands must exceed 0.8.",
        "assigned_hand": side, "pillbottle_asset": roles["{A}"],
        "scorer_root_z_reference_mm": number(1000 * (.741 + bias)),
        "positive_assigned_finger_manifold": sample_span(finger), "closed_multifinger_proxy": sample_span(closed),
        "positive_pillbottle_pad_manifold": sample_span(pad_contact),
        "terminal": {"action": len(states) - 1, "pillbottle_root_minus_scorer_reference_xyz_mm": number(1000 * offset[-1]),
                     "both_applied_grippers_open": bool(opened[-1]),
                     "raw_gripper_left_right": number(raw[-1]), "applied_gripper_left_right": number(applied[-1])},
        "missing_observations": CONTACT_LIMITS,
    }


def scan_object(initial, states, raw, applied, ep):
    actors = initial["actors"]
    archive.check(actors["scanner"]["name"] == "024_scanner" and actors["object"]["name"] == "112_tea-box",
                  "unexpected scanner or scanned object actors")
    config = actors["scanner"].get("local_reference_data", {})
    points = config.get("functional_matrix")
    matrix = np.asarray(points[0]) if isinstance(points, list) and points else np.empty(0)
    if matrix.shape != (4, 4) or "scale" not in config:
        return {"observed_pattern": "scanner_functional_reference_missing",
                "missing_observations": {**CONTACT_LIMITS, "scanner_functional_point0": "The archived point matrix or scale is missing."}}
    local = matrix[:3, :3]
    if not np.isfinite(local).all() or np.linalg.det(local) <= 0:
        return {"observed_pattern": "scanner_functional_orientation_unavailable",
                "missing_observations": {**CONTACT_LIMITS, "scanner_functional_point0_orientation": "The archived local orientation is not a proper rotation."}}
    # mat2quat in the scorer projects its matrix to a proper rotation. Project
    # the recorded local matrix first, then apply the same per-frame world pose.
    u, _, vt = np.linalg.svd(local)
    local_minus_z = -(u @ vt)[:, 2]
    axis = np.asarray([measured_pose(s["objects"]["scanner"]["pose"])[:3, :3] @ local_minus_z for s in states])
    point = np.asarray([archive.functional(initial, s, "scanner", 0) for s in states])
    offset = point - pose(states, "object")[:, :3]
    distance = np.einsum("ij,ij->i", axis, offset)
    residual = offset - distance[:, None] * axis
    lateral = (np.abs(residual) < .025).all(axis=1)
    axial = (distance > 0) & (distance < .07)
    geometry = lateral & axial
    closed = (applied < .2).all(axis=1)
    compatible = geometry & closed
    if compatible.any():
        pattern = "all_sampled_scanner_goal_conditions"
    elif geometry.any():
        pattern = "scanner_geometry_without_both_grippers_closed"
    elif not lateral.any():
        pattern = "scanner_projection_residual_never_within_xyz_tolerance"
    elif not axial.any():
        pattern = "scanner_signed_axial_distance_window_never_sampled"
    else:
        pattern = "scanner_projection_and_axial_windows_sampled_only_at_different_actions"
    roles = ep["scene_parameters"]
    contacts = {}
    for field, role in (("scanner", "{b}"), ("object", "{a}")):
        finger, proxy = finger_evidence(states, field, roles[role])
        contacts[field] = {"assigned_hand": roles[role], "positive_finger_manifold": sample_span(finger),
                           "closed_multifinger_proxy": sample_span(proxy)}

    def facts(t):
        return {"action": t, "signed_axial_distance_mm": number(1000 * distance[t]),
                "projection_residual_xyz_mm": number(1000 * residual[t]),
                "scanner_functional_minus_z_world": number(axis[t]),
                "both_grippers_closed": bool(closed[t]), "applied_gripper_left_right": number(applied[t])}

    margin = np.minimum.reduce([.025 - np.abs(residual).max(axis=1), distance, .07 - distance])
    return {
        "observed_pattern": pattern,
        "official_geometry": "Project the object root to scanner functional point 0 along that frame's local minus Z. The signed axial distance must be strictly within (0,70) mm, every world residual axis <25 mm in absolute value, and both gripper commands <0.2.",
        "object_asset": roles["{A}"], "scanner_asset": roles["{B}"], "assigned_hand_contacts": contacts,
        "projection_residual_condition": sample_span(lateral), "signed_axial_distance_condition": sample_span(axial),
        "simultaneous_scoring_geometry": sample_span(geometry), "both_applied_grippers_closed": sample_span(closed),
        "all_sampled_goal_conditions": sample_span(compatible), "closest_geometry": facts(int(np.argmax(margin))),
        "terminal": facts(len(states) - 1), "missing_observations": CONTACT_LIMITS,
    }


def place_dual_shoes(initial, states, raw, applied, ep):
    actors = initial["actors"]
    fields = ("left_shoe", "right_shoe")
    archive.check(all(actors[field]["name"] == "041_shoe" for field in fields)
                  and actors["shoe_box"]["name"] == "007_shoe-box", "unexpected shoe placement actors")
    shoes = np.stack([pose(states, field) for field in fields], axis=1)
    target_xy = np.array([0, -.13]) + [[0, -.04], [0, .04]]
    offset = shoes[:, :, :2] - target_xy
    q = shoes[:, :, 3:] * np.where(shoes[:, :, 3] < 0, -1, 1)[:, :, None]
    rotation_error = np.abs(q - [.5, .5, -.5, -.5])
    height_error = shoes[:, :, 2] - (pose(states, "shoe_box")[:, 2] + .01)[:, None]
    xy = (np.abs(offset) < .05).all(axis=2)
    orientation = (rotation_error < .07).all(axis=2)
    height = np.abs(height_error) < .03
    shoe_geometry = xy & orientation & height
    simultaneous = shoe_geometry.all(axis=1)
    opened = (applied > .8).all(axis=1)
    compatible = simultaneous & opened
    never = [field for i, field in enumerate(fields) if not shoe_geometry[:, i].any()]
    if compatible.any():
        pattern = "all_sampled_dual_shoe_goal_conditions"
    elif never:
        pattern = "at_least_one_shoe_never_sampled_in_scoring_geometry"
    elif not simultaneous.any():
        pattern = "shoe_geometries_sampled_only_at_different_actions"
    else:
        pattern = "simultaneous_shoe_geometry_without_both_grippers_open"

    measured = {}
    for i, (field, side) in enumerate(zip(fields, SIDES)):
        finger, proxy = finger_evidence(states, field, side)
        box = np.array([archive.touches(s, actors[field]["body"], actors["shoe_box"]["body"]) for s in states])
        measured[field] = {
            "xy_condition": sample_span(xy[:, i]), "orientation_condition": sample_span(orientation[:, i]),
            "height_condition": sample_span(height[:, i]), "simultaneous_shoe_geometry": sample_span(shoe_geometry[:, i]),
            "positive_assigned_finger_manifold": sample_span(finger), "closed_multifinger_proxy": sample_span(proxy),
            "positive_shoe_box_manifold": sample_span(box),
        }
    return {
        "observed_pattern": pattern,
        "official_geometry": "Left and right shoe roots must be within <50 mm per XY axis of [0,-170] and [0,-90] mm. Each sign-canonicalized wxyz must differ from [0.5,0.5,-0.5,-0.5] by <0.07 per component. Each root Z must be within <30 mm of the live box root plus 10 mm, with both gripper commands >0.8.",
        "shoe_asset": ep["scene_parameters"]["{A}"], "shoe_box_asset": ep["scene_parameters"]["{B}"],
        "shoes": measured, "shoes_with_no_sampled_scoring_geometry": never,
        "simultaneous_shoe_geometry": sample_span(simultaneous), "both_applied_grippers_open": sample_span(opened),
        "all_sampled_goal_conditions": sample_span(compatible),
        "terminal": {"action": len(states) - 1, "shoe_xy_errors_mm": number(1000 * offset[-1]),
                     "shoe_quaternion_component_errors_wxyz": number(rotation_error[-1]),
                     "shoe_height_errors_mm": number(1000 * height_error[-1]),
                     "shoe_geometry_pass": shoe_geometry[-1].tolist(), "both_grippers_open": bool(opened[-1])},
        "missing_observations": CONTACT_LIMITS,
    }


def open_laptop(initial, states, raw, applied, ep):
    actor = initial["actors"]["laptop"]
    archive.check(actor["name"] == "015_laptop", "unexpected laptop actor")
    samples = [s["objects"]["laptop"] for s in states]
    limits = actor.get("joint_limits")
    if not limits or not all(archive.atlas.is_number(v) for v in limits[0]) or any(not s.get("qpos") for s in samples):
        return {"observed_pattern": "laptop_joint_reference_missing",
                "missing_observations": {**CONTACT_LIMITS, "laptop_joint0_and_limits": "Joint 0 or its finite limits are absent from the archive."}}
    lo, hi = limits[0]
    threshold = lo + .4 * (hi - lo)
    qpos = np.asarray([s["qpos"][0] for s in samples])
    hinge = qpos >= threshold
    config = actor.get("local_reference_data", {})
    points = config.get("contact_points")
    point = points[1] if isinstance(points, list) and len(points) > 1 else None
    base = point.get("base") if isinstance(point, dict) else None
    matrix = np.asarray(point.get("matrix")) if isinstance(point, dict) else np.empty(0)
    if not base or matrix.shape != (4, 4) or "scale" not in config or any(base not in s.get("links", {}) for s in samples):
        return {"observed_pattern": "laptop_link_relative_scorer_point_missing", "joint_condition": sample_span(hinge),
                "missing_observations": {**CONTACT_LIMITS, "laptop_contact_point1": "The archived contact-point matrix, scale, or required link pose is absent."}}
    local = np.r_[matrix[:3, 3] * config["scale"], 1.]
    point_world = np.asarray([(measured_pose(s["links"][base]) @ local)[:3] for s in samples])
    side = ep["scene_parameters"]["{a}"]
    tcp = np.asarray([s["tcp_world"][side][:3] for s in states])
    distance = np.linalg.norm(tcp - point_world, axis=1)
    near = distance < .1
    compatible = hinge & near
    if compatible.any():
        pattern = "all_sampled_laptop_goal_conditions"
    elif not hinge.any():
        pattern = "official_hinge_threshold_never_sampled"
    elif not near.any():
        pattern = "assigned_tcp_nearness_window_never_sampled"
    else:
        pattern = "hinge_threshold_and_assigned_tcp_nearness_sampled_only_at_different_actions"

    def facts(t):
        return {"action": t, "joint0_rad": number(qpos[t]), "assigned_tcp_to_contact_point1_mm": number(1000 * distance[t]),
                "hinge_pass": bool(hinge[t]), "tcp_nearness_pass": bool(near[t])}

    return {
        "observed_pattern": pattern,
        "official_geometry": "Joint 0 must reach or exceed 40% of its archived limits, and the assigned TCP must be <100 mm from contact point 1 transformed by its own recorded link pose.",
        "assigned_hand": side, "laptop_asset": ep["scene_parameters"]["{A}"], "contact_point1_base_link": base,
        "joint0_limits_rad": number([lo, hi]), "scorer_joint0_threshold_rad": number(threshold),
        "joint_condition": sample_span(hinge), "assigned_tcp_nearness": sample_span(near),
        "all_sampled_goal_conditions": sample_span(compatible),
        "highest_joint0": facts(int(np.argmax(qpos))), "closest_assigned_tcp": facts(int(np.argmin(distance))),
        "terminal": facts(len(states) - 1), "missing_observations": CONTACT_LIMITS,
    }


def place_mouse_pad(initial, states, raw, applied, ep):
    actors = initial["actors"]
    archive.check(actors["mouse"]["name"] == "047_mouse" and actors["target"]["name"] == "box",
                  "unexpected mouse placement actors")
    mouse = pose(states, "mouse")
    offset = mouse[:, :2] - pose(states, "target")[:, :2]
    axes = np.abs(offset) < [.015, .012]
    xy = axes.all(axis=1)
    w, x, y, z = np.abs(mouse[:, 3:]).T
    products = np.column_stack((w * x, y * z))
    orientation_branches = np.abs(products - .49) < .015
    orientation = orientation_branches.any(axis=1)
    placed = xy & orientation
    opened = (applied > .8).all(axis=1)
    compatible = placed & opened
    if compatible.any():
        pattern = "all_sampled_mouse_pad_goal_conditions"
    elif placed.any():
        pattern = "mouse_pad_geometry_without_both_grippers_open"
    elif not xy.any():
        pattern = "mouse_pad_xy_window_never_sampled"
    elif not orientation.any():
        pattern = "mouse_quaternion_product_windows_never_sampled"
    else:
        pattern = "mouse_xy_and_orientation_sampled_only_at_different_actions"
    side = ep["scene_parameters"]["{a}"]
    finger, proxy = finger_evidence(states, "mouse", side)

    def facts(t):
        return {"action": t, "mouse_minus_pad_xy_mm": number(1000 * offset[t]),
                "abs_quaternion_wx_yz_products": number(products[t]), "xy_condition_pass": bool(xy[t]),
                "orientation_condition_pass": bool(orientation[t]), "both_grippers_open": bool(opened[t])}

    return {
        "observed_pattern": pattern,
        "official_geometry": "Mouse root XY differs from the live pad root by <[15,12] mm. Either |w*x| or |y*z| must differ from 0.49 by <0.015, with both gripper commands >0.8.",
        "mouse_asset": ep["scene_parameters"]["{A}"], "assigned_hand": side,
        "positive_assigned_finger_manifold": sample_span(finger), "closed_multifinger_proxy": sample_span(proxy),
        "sampled_x_and_y_conditions": {axis: sample_span(axes[:, i]) for i, axis in enumerate("xy")},
        "xy_condition": sample_span(xy), "wx_product_condition": sample_span(orientation_branches[:, 0]),
        "yz_product_condition": sample_span(orientation_branches[:, 1]), "orientation_condition": sample_span(orientation),
        "simultaneous_xy_and_orientation": sample_span(placed), "both_applied_grippers_open": sample_span(opened),
        "all_sampled_goal_conditions": sample_span(compatible),
        "closest_xy": facts(int(np.argmin(np.max(np.abs(offset) / [.015, .012], axis=1)))),
        "terminal": facts(len(states) - 1), "missing_observations": CONTACT_LIMITS,
    }


def dump_bin_bigbin(initial, states, raw, applied, ep):
    actors = initial["actors"]
    spheres = tuple(f"sphere_lst[{i}]" for i in range(5))
    archive.check(actors["deskbin"]["name"] == "063_tabletrashbin" and actors["dustbin"]["name"] == "011_dustbin",
                  "unexpected bin actors")
    if not all(field in actors for field in spheres):
        return {"observed_pattern": "official_sphere_roster_missing",
                "missing_observations": {**CONTACT_LIMITS, "five_scored_sphere_roots": "At least one official indexed sphere is absent from the archived actor roster."}}
    archive.check(set(spheres) == {field for field in actors if field.startswith("sphere_lst[")}
                  and all(actors[field]["name"] == "garbage" for field in spheres), "unexpected scored sphere roster")
    desk_z = pose(states, "deskbin")[:, 2]
    sphere_z = np.stack([pose(states, field)[:, 2] for field in spheres], axis=1)
    elevated = desk_z >= 1.
    in_band = (sphere_z >= .13) & (sphere_z <= .25)
    simultaneous = in_band.all(axis=1)
    compatible = elevated & simultaneous
    never = [field for i, field in enumerate(spheres) if not in_band[:, i].any()]
    if compatible.any():
        pattern = "all_sampled_bin_dump_goal_conditions"
    elif not elevated.any():
        pattern = "deskbin_height_never_sampled_at_1000mm_or_above"
    elif never:
        pattern = "at_least_one_sphere_never_sampled_in_height_band"
    elif not simultaneous.any():
        pattern = "sphere_height_bands_sampled_only_at_different_actions"
    else:
        pattern = "all_spheres_in_height_band_without_required_deskbin_height"
    occupancy = in_band.sum(axis=1)
    best = int(np.argmax(occupancy))
    peak_deskbin = int(np.argmax(desk_z))
    return {
        "observed_pattern": pattern,
        "official_geometry": "Deskbin root Z must be >=1000 mm and all five sphere root Z values must simultaneously lie in [130,250] mm. The scorer does not test sphere XY containment, gripper commands, or contact.",
        "deskbin_asset": ep["scene_parameters"]["{A}"],
        "deskbin_height_condition": sample_span(elevated),
        "sampled_height_band_by_sphere": {field: sample_span(in_band[:, i]) for i, field in enumerate(spheres)},
        "spheres_never_sampled_in_height_band": never, "simultaneous_sphere_height_bands": sample_span(simultaneous),
        "all_sampled_goal_conditions": sample_span(compatible),
        "sphere_count_in_band_by_action": {str(k): int(np.count_nonzero(occupancy == k)) for k in range(len(spheres) + 1)},
        "sphere_count_in_band_while_deskbin_elevated": {
            str(k): int(np.count_nonzero((occupancy == k) & elevated)) for k in range(len(spheres) + 1)},
        "highest_deskbin": {"action": peak_deskbin, "root_z_mm": number(1000 * desk_z[peak_deskbin])},
        "best_sampled_sphere_band_count": {"action": best, "sphere_count": int(occupancy[best])},
        "terminal": {"action": len(states) - 1, "deskbin_root_z_mm": number(1000 * desk_z[-1]),
                     "sphere_root_z_mm": number(1000 * sphere_z[-1]), "spheres_in_band": in_band[-1].tolist()},
        "missing_observations": CONTACT_LIMITS,
    }


def place_container_plate(initial, states, raw, applied, ep):
    actors = initial["actors"]
    roles = ep["scene_parameters"]
    archive.check(actors["container"]["name"] == roles["{B}"].split("/")[0] and actors["plate"]["name"] == "003_plate",
                  "unexpected container placement actors")
    offset = pose(states, "container")[:, :3] - pose(states, "plate")[:, :3]
    opened = (applied > .8).all(axis=1)
    side = roles["{a}"]
    finger, closed = finger_evidence(states, "container", side)
    plate_contact = np.array([archive.touches(s, actors["container"]["body"], actors["plate"]["body"]) for s in states])
    return {
        **placement_observations(offset, .03, opened, xy_tolerance=(.05, .05)),
        "official_geometry": "Container root XYZ must differ from the live plate root by strictly less than [50,50,30] mm per axis and both gripper commands must exceed 0.8.",
        "assigned_hand": side, "container_asset": roles["{B}"], "plate_asset": roles["{A}"],
        "positive_assigned_finger_manifold": sample_span(finger), "closed_multifinger_proxy": sample_span(closed),
        "positive_container_plate_manifold": sample_span(plate_contact),
        "terminal": {"action": len(states) - 1, "container_minus_plate_root_xyz_mm": number(1000 * offset[-1]),
                     "both_applied_grippers_open": bool(opened[-1]), "applied_gripper_left_right": number(applied[-1])},
        "missing_observations": CONTACT_LIMITS,
    }


def link_point_series(initial, states, field, reference, index):
    config = initial["actors"][field]["local_reference_data"]
    points = config.get(reference)
    point = points[index] if isinstance(points, list) and len(points) > index else None
    if not isinstance(point, dict) or "scale" not in config:
        return None, None
    base = point.get("base")
    matrix = np.asarray(point.get("matrix"))
    links = [s["objects"][field].get("links", {}) for s in states]
    if not base or matrix.shape != (4, 4) or any(poses.get(base) is None for poses in links):
        return None, None
    local = np.r_[matrix[:3, 3] * config["scale"], 1.]
    world = np.asarray([(measured_pose(poses[base]) @ local)[:3] for poses in links])
    return base, world


def lift_pot(initial, states, raw, applied, ep):
    archive.check(initial["actors"]["pot"]["name"] == "060_kitchenpot", "unexpected pot actor")
    pot = pose(states, "pot")
    q = pot[:, 3:] / np.linalg.norm(pot[:, 3:], axis=1, keepdims=True)
    up = 1 - 2 * np.sum(q[:, 1:3] ** 2, axis=1)
    raised, upright = pot[:, 2] > .82, up > .8
    hands = archive.actor_contacts(initial, states, "pot")
    missing = {}
    distances = {}
    for i, side in enumerate(SIDES):
        base, point = link_point_series(initial, states, "pot", "contact_points", i)
        if point is None:
            missing[f"pot_contact_point_{i}"] = "The scorer's handle point matrix, scale, or link pose is absent."
            continue
        tcp = np.asarray([s["tcp_world"][side][:3] for s in states])
        distance = np.linalg.norm(tcp - point, axis=1)
        distances[side] = distance
        k = int(np.argmin(distance))
        hands[side].update({"scorer_contact_point_base_link": base, "tcp_within_30mm": sample_span(distance < .03),
                            "closest_tcp": {"action": k, "distance_mm": number(1000 * distance[k])}})
    compatible = None if missing else raised & upright & (distances["left"] < .03) & (distances["right"] < .03)
    if not raised.any():
        pattern = "pot_height_threshold_never_sampled"
    elif not (raised & upright).any():
        pattern = "pot_height_without_upright_orientation"
    elif compatible is None:
        pattern = "pot_handle_scorer_point_missing"
    elif compatible.any():
        pattern = "all_sampled_pot_lift_goal_conditions"
    else:
        pattern = "pot_height_and_orientation_without_simultaneous_both_handle_nearness"

    def facts(t):
        return {"action": t, "pot_root_z_mm": number(1000 * pot[t, 2]), "pot_local_up_dot_world_up": number(up[t]),
                "tcp_to_assigned_handle_point_mm": {side: number(1000 * v[t]) for side, v in distances.items()}}

    return {
        "observed_pattern": pattern, "pot_asset": ep["scene_parameters"]["{A}"],
        "official_geometry": "Pot root Z >820 mm, local +Z dot world +Z >0.8, and left/right TCPs each <30 mm from pot link-relative contact points 0/1 respectively.",
        "pot_height_condition": sample_span(raised), "pot_upright_condition": sample_span(upright),
        "simultaneous_height_and_upright": sample_span(raised & upright), "hands": hands,
        "all_sampled_goal_conditions": None if compatible is None else sample_span(compatible),
        "peak_root_height": facts(int(np.argmax(pot[:, 2]))), "terminal": facts(len(states) - 1),
        "missing_observations": {**CONTACT_LIMITS, **missing},
    }


def place_cans_plasticbox(initial, states, raw, applied, ep):
    actors = initial["actors"]
    archive.check(actors["plasticbox"]["name"] == "062_plasticbox" and
                  all(actors[f"object{i}"]["name"] == "071_can" for i in (1, 2)), "unexpected plastic box actors")
    config = actors["plasticbox"]["local_reference_data"]
    matrices = config.get("functional_matrix")
    if "scale" not in config or not isinstance(matrices, list) or len(matrices) < 2:
        return {"observed_pattern": "plasticbox_scorer_points_missing",
                "missing_observations": {**CONTACT_LIMITS, "plasticbox_points_0_and_1": "The archived functional point matrices or scale are absent."}}
    target = np.asarray([[archive.functional(initial, s, "plasticbox", i)[:2] for i in (0, 1)] for s in states])
    opened = (applied > .8).all(axis=1)
    near_by_can, cans = [], {}
    for i, (side, role) in enumerate(zip(SIDES, ("{A}", "{C}")), 1):
        field = f"object{i}"
        xyz = pose(states, field)[:, :3]
        distances = np.linalg.norm(xyz[:, None, :2] - target, axis=2)
        nearest = distances.min(axis=1)
        near = nearest < .04
        near_by_can.append(near)
        finger, proxy = finger_evidence(states, field, side)
        contact_with_box = np.asarray([archive.touches(s, actors[field]["body"], actors["plasticbox"]["body"]) for s in states])
        k = int(np.argmin(nearest))
        cans[field] = {
            "asset": ep["scene_parameters"][role], "expert_hand": side,
            "xy_near_either_scorer_point": sample_span(near),
            "xy_near_either_point_while_both_grippers_open": sample_span(near & opened),
            "closest_xy": {"action": k, "point_index": int(distances[k].argmin()), "distance_mm": number(1000 * nearest[k])},
            "terminal_xy_distances_to_points_0_and_1_mm": number(1000 * distances[-1]),
            "peak_rise_from_measured_reset_mm": number(1000 * (xyz[:, 2].max() - initial["state"]["objects"][field]["pose"][2])),
            "positive_expert_hand_manifold": sample_span(finger), "closed_multifinger_proxy": sample_span(proxy),
            "positive_can_box_manifold": sample_span(contact_with_box),
        }
    simultaneous = near_by_can[0] & near_by_can[1]
    compatible = simultaneous & opened
    if compatible.any():
        pattern = "all_sampled_two_can_goal_conditions"
    elif simultaneous.any():
        pattern = "both_can_targets_without_both_grippers_open"
    elif all(mask.any() for mask in near_by_can):
        pattern = "can_xy_targets_reached_only_at_different_actions"
    else:
        pattern = "at_least_one_can_never_sampled_within_40mm_of_either_target"
    return {
        "observed_pattern": pattern, "plasticbox_asset": ep["scene_parameters"]["{B}"], "cans": cans,
        "official_geometry": "Each can independently needs planar Euclidean distance <40 mm to either live functional point (0 or 1) along with both normalized gripper commands >0.8. Different points, vertical placement and contact are not scoring gates.",
        "both_cans_xy_condition": sample_span(simultaneous), "both_grippers_open": sample_span(opened),
        "all_sampled_goal_conditions": sample_span(compatible), "missing_observations": CONTACT_LIMITS,
    }


def press_stapler(initial, states, raw, applied, ep):
    actor = initial["actors"]["stapler"]
    archive.check(actor["name"] == "048_stapler" and actor["kind"] == "rigid", "unexpected press stapler actor")
    config = actor["local_reference_data"]
    points = config.get("contact_points_pose")
    if "scale" not in config or not isinstance(points, list) or len(points) < 3:
        return {"observed_pattern": "stapler_scorer_point_missing",
                "missing_observations": {**CONTACT_LIMITS, "stapler_contact_point_2": "The archived contact point matrix or scale is absent."}}
    local = np.r_[np.asarray(points[2])[:3, 3] * config["scale"], 1.]
    before = initial["state"]["objects"]["stapler"]["pose"]
    reference = initial.get("task_reference")
    if reference is not None:
        archive.check(reference["contact_point_id"] == 2 and
                      np.allclose((measured_pose(before) @ local)[:3], reference["center_world_m"], atol=1e-6, rtol=0),
                      "live stapler contact point does not match the reset receipt")
    centers = np.asarray([(measured_pose(p) @ local)[:3] for p in pose(states, "stapler")])
    hands = {label: side for side, g in initial["grippers"].items()
             for label in g["driven_contact_bodies"] + g["fixed_contact_bodies"]}
    offset = np.full((len(states), 3), np.nan)
    contact = np.zeros(len(states), dtype=bool)
    contacts_by_hand = {side: contact.copy() for side in SIDES}
    for i, state in enumerate(states):
        deltas = []
        for a, b, count, *rest in state["contacts"]:
            other = b if a == actor["body"] else a if b == actor["body"] else None
            if other in hands:
                archive.check(len(rest) == 1 and count == len(rest[0]) > 0, "incomplete scored stapler contact positions")
                deltas.extend(np.asarray(rest[0]) - centers[i])
                contacts_by_hand[hands[other]][i] = True
        if deltas:
            contact[i] = True
            offset[i] = min(deltas, key=lambda delta: np.max(np.abs(delta)))
    max_error = np.max(np.abs(offset), axis=1)
    inside = contact & (max_error < .03)
    boundary = contact & (np.abs(max_error - .03) <= archive.EPS)
    if (inside & ~boundary).any():
        pattern = "stapler_contact_sampled_inside_press_box"
    elif boundary.any():
        pattern = "stapler_contact_near_strict_threshold"
    elif contact.any():
        pattern = "sampled_stapler_contacts_outside_press_box"
    else:
        pattern = "no_sampled_scoring_gripper_contact_with_stapler"
    best = int(np.nanargmin(max_error)) if contact.any() else None
    return {
        "observed_pattern": pattern, "stapler_asset": ep["scene_parameters"]["{A}"],
        "expert_hand": ep["scene_parameters"]["{a}"],
        "official_geometry": "A contact point from any official gripper link against the stapler must be strictly within 30 mm on every axis of the current stapler contact point 2. A single passing scorer substep latches success.",
        "scoring_gripper_contact": sample_span(contact), "contact_by_hand": {side: sample_span(mask) for side, mask in contacts_by_hand.items()},
        "contacts_within_rounding_band": sample_span(boundary), "all_sampled_goal_conditions": sample_span(inside),
        "closest_contact": None if best is None else {"action": best, "xyz_offset_mm": number(1000 * offset[best]),
                                                      "max_absolute_axis_error_mm": number(1000 * max_error[best])},
        "missing_observations": CONTACT_LIMITS,
    }


def put_object_cabinet(initial, states, raw, applied, ep):
    roles = ep["scene_parameters"]
    actors = initial["actors"]
    archive.check(actors["cabinet"]["name"] == "036_cabinet" and actors["object"]["name"] == roles["{A}"].split("/")[0],
                  "unexpected cabinet actors")
    missing = {**CONTACT_LIMITS, "expert_origin_z": "The scorer uses the value cached in expert play_once before the measured reset. The archive records only the measured object root, not this expert value."}
    base, target = link_point_series(initial, states, "cabinet", "functional_points", 0)
    if target is None:
        return {"observed_pattern": "cabinet_scorer_point_missing",
                "missing_observations": {**missing, "cabinet_functional_point_0": "The drawer's reference matrix, scale, or link pose is absent."}}
    obj = pose(states, "object")[:, :3]
    offset = obj[:, :2] - target[:, :2]
    axes = np.abs(offset) < .05
    xy = axes.all(axis=1)
    side = roles["{a}"]
    opened = applied[:, SIDES.index(side)] > .8
    known_gates = xy & opened
    if known_gates.any():
        pattern = "cabinet_xy_and_open_sampled_expert_height_reference_missing"
    elif xy.any():
        pattern = "cabinet_xy_without_assigned_gripper_open"
    else:
        pattern = "cabinet_drawer_xy_window_never_sampled"
    delta = np.abs(offset).max(axis=1)
    best = int(np.argmin(delta))
    best_open = min(np.flatnonzero(opened), key=delta.__getitem__, default=None)
    initial_object_z = initial["state"]["objects"]["object"]["pose"][2]
    link_start = np.asarray(initial["state"]["objects"]["cabinet"]["links"][base][:3])
    link_positions = np.asarray([s["objects"]["cabinet"]["links"][base][:3] for s in states])

    def facts(t):
        if t is None:
            return None
        return {"action": int(t), "object_minus_live_target_xy_mm": number(1000 * offset[t]),
                "object_root_z_mm": number(1000 * obj[t, 2]), "assigned_gripper_open": bool(opened[t])}

    return {
        "observed_pattern": pattern, "assigned_object_hand": side, "object_asset": roles["{A}"],
        "official_geometry": "Object root must be within 50 mm per XY axis of the live drawer-link functional point 0, with the assigned object gripper >0.8 and 7 mm < Z minus expert origin_z <120 mm.",
        "scorer_drawer_link": base, "max_drawer_link_shift_from_reset_mm": number(1000 * np.linalg.norm(link_positions - link_start, axis=1).max()),
        "peak_object_rise_from_measured_reset_mm": number(1000 * (obj[:, 2].max() - initial_object_z)),
        "axes_within_tolerance": {axis: sample_span(axes[:, i]) for i, axis in enumerate("xy")},
        "object_to_drawer_xy_condition": sample_span(xy), "assigned_gripper_open": sample_span(opened),
        "simultaneous_observable_goal_conditions": sample_span(known_gates), "all_sampled_goal_conditions": None,
        "object_hand_contacts": archive.actor_contacts(initial, states, "object")[side],
        "closest_xy": facts(best), "closest_xy_while_assigned_gripper_open": facts(best_open),
        "terminal": facts(len(states) - 1), "missing_observations": missing,
    }


def rotate_qrcode(initial, states, raw, applied, ep):
    archive.check(initial["actors"]["qrcode"]["name"] == "070_paymentsign", "unexpected QR-code actor")
    qrcode = pose(states, "qrcode")
    errors = qrcode[:, 3:] * np.where(qrcode[:, 3:4] < 0, -1, 1) - [.707, .707, 0, 0]
    components = np.abs(errors) < .05
    aligned = components.all(axis=1)
    opened = (applied > .8).all(axis=1)
    bias = initial["scene_randomization"].get("table_z_bias")
    if not archive.atlas.is_number(bias):
        return {"observed_pattern": "qrcode_scorer_table_height_bias_missing", "orientation_condition": sample_span(aligned),
                "missing_observations": {**CONTACT_LIMITS, "table_z_bias": "The realized table height bias is absent from reset telemetry."}}
    z_limit = .75 + bias
    low = qrcode[:, 2] < z_limit
    geometry = aligned & low
    compatible = geometry & opened
    if compatible.any():
        pattern = "all_sampled_qrcode_goal_conditions"
    elif geometry.any():
        pattern = "qrcode_orientation_and_height_without_both_grippers_open"
    elif not aligned.any():
        pattern = "qrcode_orientation_window_never_sampled"
    else:
        pattern = "qrcode_orientation_without_simultaneous_scoring_height"
    roles = ep["scene_parameters"]
    side = roles["{a}"]
    finger, proxy = finger_evidence(states, "qrcode", side)
    absolute_error = np.max(np.abs(errors), axis=1)
    nearest = int(np.argmin(absolute_error))
    low_and_open = min(np.flatnonzero(low & opened), key=absolute_error.__getitem__, default=None)

    def facts(t):
        if t is None:
            return None
        return {"action": int(t), "qrcode_root_z_mm": number(1000 * qrcode[t, 2]), "signed_q_error_wxyz": number(errors[t]),
                "orientation_pass": bool(aligned[t]), "height_pass": bool(low[t]), "both_grippers_open": bool(opened[t])}

    return {
        "observed_pattern": pattern, "qrcode_asset": roles["{A}"], "expert_hand": side,
        "official_geometry": "Flip the stored quaternion sign only when w <0. Require each WXYZ error from [0.707,0.707,0,0] to be <0.05 in absolute value, root Z <0.75 m plus table height bias, and both normalized gripper commands >0.8.",
        "root_z_strict_upper_limit_mm": number(1000 * z_limit),
        "quaternion_component_gates": {q: sample_span(components[:, i]) for i, q in enumerate("wxyz")},
        "orientation_condition": sample_span(aligned), "height_condition": sample_span(low), "both_grippers_open": sample_span(opened),
        "simultaneous_orientation_and_height": sample_span(geometry), "all_sampled_goal_conditions": sample_span(compatible),
        "positive_expert_hand_manifold": sample_span(finger), "closed_multifinger_proxy": sample_span(proxy),
        "peak_root_height": facts(int(np.argmax(qrcode[:, 2]))), "closest_orientation": facts(nearest),
        "closest_orientation_during_low_both_open": facts(low_and_open), "terminal": facts(len(states) - 1),
        "missing_observations": CONTACT_LIMITS,
    }


def rigid_functional_series(initial, states, requested_points):
    points, missing = {}, {}
    for field, index in requested_points:
        config = initial["actors"][field]["local_reference_data"]
        matrices = config.get("functional_matrix")
        if "scale" not in config or not isinstance(matrices, list) or len(matrices) <= index:
            missing[f"{field}_functional_point_{index}"] = "The archived scorer point matrix or scale is absent."
        else:
            points[field, index] = np.asarray([archive.functional(initial, s, field, index) for s in states])
    return points, missing


def sampled_placement_gates(**conditions):
    simultaneous = np.logical_and.reduce(list(conditions.values()))
    return {
        "observed_pattern": ("all_sampled_placement_goal_conditions" if simultaneous.any()
                             else "placement_conditions_never_sampled_together"),
        "sampled_scoring_conditions": {name: sample_span(mask) for name, mask in conditions.items()},
        "all_sampled_goal_conditions": sample_span(simultaneous),
    }


def place_bread_skillet(initial, states, raw, applied, ep):
    actors = initial["actors"]
    archive.check(actors["bread"]["name"] == "075_bread" and actors["skillet"]["name"] == "106_skillet",
                  "unexpected bread and skillet actors")
    points, missing = rigid_functional_series(initial, states, (("skillet", 0),))
    bias = initial["scene_randomization"].get("table_z_bias")
    if not archive.atlas.is_number(bias):
        missing["table_z_bias"] = "The realized table height bias is absent from reset telemetry."
    if missing:
        return {"observed_pattern": "skillet_scorer_reference_missing", "missing_observations": {**CONTACT_LIMITS, **missing}}
    target = points["skillet", 0]
    bread = pose(states, "bread")[:, :3]
    xy = bread[:, :2] - target[:, :2]
    threshold = .76 + bias
    contact = np.asarray([archive.touches(s, actors["bread"]["body"], actors["skillet"]["body"]) for s in states])
    return {
        **sampled_placement_gates(x_alignment=np.abs(xy[:, 0]) < .035, y_alignment=np.abs(xy[:, 1]) < .035,
                                 skillet_point_height=target[:, 2] > threshold, bread_root_height=bread[:, 2] > threshold),
        "official_geometry": "Bread root XY must align per axis to the live skillet functional point 0 within 35 mm, while both bread root Z and skillet point Z strictly exceed 760 mm plus table bias.",
        "bread_asset": ep["scene_parameters"]["{B}"], "skillet_asset": ep["scene_parameters"]["{A}"],
        "expert_skillet_hand": ep["scene_parameters"]["{a}"], "height_threshold_mm": number(1000 * threshold),
        "positive_bread_skillet_manifold": sample_span(contact),
        "terminal": {"action": len(states) - 1, "bread_minus_skillet_point_xy_mm": number(1000 * xy[-1]),
                     "bread_and_skillet_point_z_mm": number(1000 * np.asarray([bread[-1, 2], target[-1, 2]]))},
        "missing_observations": CONTACT_LIMITS,
    }


def place_burger_fries(initial, states, raw, applied, ep):
    actors = initial["actors"]
    archive.check(all(actors[field]["name"] == name for field, name in
                      (("tray", "008_tray"), ("hamburg", "006_hamburg"), ("frenchfries", "005_french-fries"))),
                  "unexpected burger and fries actors")
    points, missing = rigid_functional_series(initial, states, (("tray", 0), ("tray", 1), ("hamburg", 0), ("frenchfries", 0)))
    if missing:
        return {"observed_pattern": "tray_scorer_reference_missing", "missing_observations": {**CONTACT_LIMITS, **missing}}
    burger = np.linalg.norm(points["hamburg", 0][:, :2] - points["tray", 0][:, :2], axis=1)
    fries = np.linalg.norm(points["frenchfries", 0][:, :2] - points["tray", 1][:, :2], axis=1)
    return {
        **sampled_placement_gates(burger_point_to_tray_0=burger < .08, fries_point_to_tray_1=fries < .08,
                                 both_grippers_open=(applied > .8).all(axis=1)),
        "official_geometry": "Burger functional point 0 must be within 80 mm planar distance of tray point 0, fries functional point 0 within 80 mm of tray point 1, and both gripper commands strictly above 0.8.",
        "burger_asset": ep["scene_parameters"]["{A}"], "tray_asset": ep["scene_parameters"]["{B}"],
        "fries_asset": ep["scene_parameters"]["{C}"], "tray_local_scale": actors["tray"]["local_reference_data"]["scale"],
        "terminal": {"action": len(states) - 1, "burger_and_fries_xy_distances_to_assigned_points_mm": number(1000 * np.asarray([burger[-1], fries[-1]])),
                     "applied_gripper_left_right": number(applied[-1])},
        "missing_observations": CONTACT_LIMITS,
    }


def place_empty_cup(initial, states, raw, applied, ep):
    actors = initial["actors"]
    archive.check(actors["cup"]["name"] == "021_cup" and actors["coaster"]["name"] == "019_coaster",
                  "unexpected cup and coaster actors")
    points, missing = rigid_functional_series(initial, states, (("cup", 0), ("coaster", 0)))
    if missing:
        return {"observed_pattern": "cup_scorer_reference_missing", "missing_observations": {**CONTACT_LIMITS, **missing}}
    offset = points["cup", 0] - points["coaster", 0]
    horizontal_squared = np.sum(offset[:, :2] ** 2, axis=1)
    contact = np.asarray([archive.touches(s, actors["cup"]["body"], actors["coaster"]["body"]) for s in states])
    return {
        **sampled_placement_gates(cup_point_planar_distance=horizontal_squared < .035**2,
                                 cup_point_height_error=np.abs(offset[:, 2]) < .015,
                                 both_grippers_open=(applied > .8).all(axis=1)),
        "official_geometry": "Cup and coaster functional points 0 must be less than 35 mm apart horizontally and 15 mm apart in Z, with both gripper commands strictly above 0.8.",
        "cup_asset": ep["scene_parameters"]["{A}"], "coaster_asset": ep["scene_parameters"]["{B}"],
        "positive_cup_coaster_manifold": sample_span(contact),
        "terminal": {"action": len(states) - 1, "cup_minus_coaster_functional_point_xyz_mm": number(1000 * offset[-1]),
                     "applied_gripper_left_right": number(applied[-1])},
        "missing_observations": CONTACT_LIMITS,
    }


def place_object_stand(initial, states, raw, applied, ep):
    roles = ep["scene_parameters"]
    actors = initial["actors"]
    archive.check(actors["object"]["name"] == roles["{A}"].split("/")[0] and actors["displaystand"]["name"] == "074_displaystand",
                  "unexpected display stand actors")
    offset = pose(states, "object")[:, :3] - pose(states, "displaystand")[:, :3]
    contact = np.asarray([archive.touches(s, actors["object"]["body"], actors["displaystand"]["body"]) for s in states])
    return {
        **sampled_placement_gates(root_x_alignment=np.abs(offset[:, 0]) < .03, root_y_alignment=np.abs(offset[:, 1]) < .03,
                                 both_grippers_open=(applied > .8).all(axis=1)),
        "official_geometry": "Object and stand live roots must differ by strictly less than 30 mm per XY axis, with both gripper commands strictly above 0.8.",
        "object_asset": roles["{A}"], "stand_asset": roles["{B}"], "expert_hand": roles["{a}"],
        "positive_object_stand_manifold": sample_span(contact),
        "terminal": {"action": len(states) - 1, "object_minus_displaystand_root_xyz_mm": number(1000 * offset[-1]),
                     "applied_gripper_left_right": number(applied[-1])},
        "missing_observations": CONTACT_LIMITS,
    }


def place_shoe(initial, states, raw, applied, ep):
    actors = initial["actors"]
    archive.check(actors["shoe"]["name"] == "041_shoe" and actors["target_block"]["name"] == "box", "unexpected single shoe actors")
    shoe = pose(states, "shoe")
    xy = shoe[:, :2] - [0, -.08]
    q = shoe[:, 3:] * np.where(shoe[:, 3:4] < 0, -1, 1)
    err = q - [.5, .5, -.5, -.5]
    quat = {f"quaternion_{key}": np.abs(err[:, i]) < .07 for i, key in enumerate("wxyz")}
    return {
        **sampled_placement_gates(root_x_alignment=np.abs(xy[:, 0]) < .05, root_y_alignment=np.abs(xy[:, 1]) < .02,
                                 **quat, both_grippers_open=(applied > .8).all(axis=1)),
        "official_geometry": "Shoe root XY must differ from the fixed [0,-80] mm target by <[50,20] mm per axis. After a whole-quaternion sign flip when w <0, each component must be within 0.07 of [0.5,0.5,-0.5,-0.5], and both commands >0.8.",
        "shoe_asset": ep["scene_parameters"]["{A}"], "expert_hand": ep["scene_parameters"]["{a}"],
        "terminal": {"action": len(states) - 1, "shoe_minus_fixed_goal_xy_mm": number(1000 * xy[-1]),
                     "signed_quaternion_error_wxyz": number(err[-1]), "applied_gripper_left_right": number(applied[-1])},
        "missing_observations": CONTACT_LIMITS,
    }


def read_case(task, ep, meta, raw):
    tel = meta["telemetry"]
    archive.check(tel["sha256"] == archive.sha(raw["physics.jsonl.gz"]), "physics digest mismatch")
    if tel["status"] != "complete":
        result={"observed_pattern": "incomplete_physics"}
        if task in CAN_TASKS:result["missing_observations"]={"complete_physics":"telemetry status is not complete"}
        if task in PHASE_TASKS:
            result["missing_observations"] = {"complete_physics": "telemetry status is not complete", **CONTACT_LIMITS}
            if task == "place_fan":
                result["missing_observations"].update(FAN_TARGET_LIMIT)
            if task == "stamp_seal":
                result["missing_observations"].update(SEAL_IMPRINT_LIMIT)
        return result
    frames = map(json.loads, gzip.decompress(raw["physics.jsonl.gz"]).splitlines())
    reset, *rows = frames
    actions = [x for x in map(json.loads, raw["trajectory.jsonl"].splitlines()) if x["event"] == "executed_action"]
    archive.check(reset["event"] == "initial" and reset["state"] == tel["initial"], "physical reset differs")
    states = [r["state"] for r in rows]
    archive.check(len(states) == len(actions) == ep["timesteps"] and all(
        r["event"] == "executed_action" and r["timestep"] == s["action_index"] == a["timestep"] == j and not s.get("missing")
        for j, (r, s, a) in enumerate(zip(rows, states, actions))), "unaligned or incomplete action samples")
    raw_commands, applied = command_data(states, actions)
    readers = {"pick_dual_bottles": pick, "pick_diverse_bottles": pick, "move_stapler_pad": stapler, "place_object_basket": basket,
               "move_can_pot":move_can_pot,"place_can_basket":place_can_basket,
               "stack_blocks_three": stack_blocks_three, "put_bottles_dustbin": put_bottles_dustbin,
               "place_object_scale": place_object_scale, "handover_mic": handover_mic,
               "place_fan": place_fan, "stamp_seal": stamp_seal,
               "place_a2b_left": place_a2b_left, "stack_bowls_three": stack_bowls_three,
               "place_a2b_right": place_a2b_right, "place_bread_basket": place_bread_basket,
               "handover_block": handover_block, "move_pillbottle_pad": move_pillbottle_pad,
               "scan_object": scan_object, "place_dual_shoes": place_dual_shoes, "open_laptop": open_laptop,
               "place_mouse_pad": place_mouse_pad, "dump_bin_bigbin": dump_bin_bigbin, "place_container_plate": place_container_plate,
               "lift_pot": lift_pot, "place_cans_plasticbox": place_cans_plasticbox, "press_stapler": press_stapler,
               "put_object_cabinet": put_object_cabinet, "rotate_qrcode": rotate_qrcode,
               "place_bread_skillet": place_bread_skillet, "place_burger_fries": place_burger_fries,
               "place_empty_cup": place_empty_cup, "place_object_stand": place_object_stand, "place_shoe": place_shoe}
    return readers[task](reset["state"], states, raw_commands, applied, ep)


def report(paths, selected_tasks=None):
    selected=DEFAULT_TASKS if selected_tasks is None else set(selected_tasks)
    archive.check(bool(selected) and selected<=TASKS,"unknown or empty manipulation task selection")
    records, details, receipts = {}, defaultdict(list), {}
    for path in paths:
        required_tasks, visited = set(), set()
        pending = {}
        manifest = None
        with tarfile.open(path, "r|*") as stream:
            for member in stream:
                if not member.isfile():
                    continue
                name = PurePosixPath(member.name)
                if name.as_posix() == "snapshot_manifest.json":
                    manifest = json.load(stream.extractfile(member))
                    archive.check(manifest["schema"] == "lingbot-atlas-archive-v1", "unknown snapshot")
                    for k, v in manifest["committed"].items():
                        archive.check(k not in receipts or receipts[k] == v, f"conflicting cumulative receipt {k}")
                        receipts[k] = v
                    continue
                parts = name.parts
                if len(parts) == 3 and parts[0] == "runs" and parts[2] == "run.json":
                    run = json.load(stream.extractfile(member))
                    archive.check_protocol(run, parts[1], parts[1] in selected)
                    if parts[1] in selected & (PHASE_TASKS - {"put_bottles_dustbin"}):
                        sources = run["protocol"]["robotwin_file_sha256"]
                        for helper in ("_base_task.py", "robot/robot.py"):
                            archive.check(sources[f"envs/{helper}"] == archive.sha((archive.ACTOR_SOURCES / helper).read_bytes()),
                                          f"gripper scorer source differs from archived {helper} for {parts[1]}")
                    required_tasks.add(parts[1])
                    continue
                if len(parts) != 6 or parts[0] != "runs" or parts[1] != parts[2] or parts[3] != "rollouts":
                    continue
                task = parts[1]
                required = {"episode.json", "atlas.json"}
                if task in selected:
                    required.update({"physics.jsonl.gz", "trajectory.jsonl"})
                if name.name not in required:
                    continue
                raw = pending.setdefault(name.parent, {})
                archive.check(name.name not in raw, f"duplicate tar member {name}")
                raw[name.name] = stream.extractfile(member).read()
                if raw.keys() != required:
                    continue
                del pending[name.parent]
                ep = json.loads(raw["episode.json"])
                meta = json.loads(raw["atlas.json"])
                slot = f"{task}/{ep['episode_index']:03d}"
                seed = ep["actual_seed"]
                key = (task, seed)
                archive.check(task in required_tasks and ep["task"] == task and manifest and slot in manifest["committed"]
                              and slot not in visited and ep["setting"] == "demo_randomized" and type(ep["official_success"]) is bool,
                              f"invalid committed identity {slot}")
                match = manifest["committed"][slot]
                sha = {k: archive.sha(v) for k, v in raw.items()}
                archive.check(match["path"] == str(name.parent / "episode.json") and match["sha256"] == sha["episode.json"]
                              and match["actual_seed"] == seed and match["official_success"] == ep["official_success"]
                              and all(ep[k] == meta[k] for k in archive.atlas.EPISODE_IDENTITY), f"mixed receipts {slot}")
                visited.add(slot)
                if key in records:
                    archive.check(records[key][0] == sha, f"conflicting duplicate seed {key}")
                    continue
                y, mode = ep["official_success"], meta["failure_mode"]
                records[key] = (sha, y, mode)
                if task in selected:
                    row = {
                        "seed": seed, "official_success": y, "original_failure_mode": mode,
                        "steps": ep["timesteps"], "scene_parameters": ep["scene_parameters"],
                        "source": str(path), "episode_directory": str(name.parent), "artifact_sha256": sha,
                        "measurements": read_case(task, ep, meta, raw)}
                    if task in PHASE_TASKS:
                        row["original_failure_stage"] = meta["failure_stage"]
                    details[task].append(row)
        archive.check(manifest is not None and not pending and visited == set(manifest["includes"]), f"incomplete snapshot {path}")
    tasks = {}
    for task in sorted(selected):
        rows = sorted(details[task], key=lambda r: r["seed"])
        tasks[task]={"episodes":rows,"total":len(rows),"official_successes":sum(r["official_success"] for r in rows),
            "patterns_among_official_failures":dict(Counter(r["measurements"]["observed_pattern"] for r in rows if not r["official_success"]))}
        if task in CAN_TASKS | PHASE_TASKS:
            tasks[task]["episodes_with_missing_observations"]=dict(Counter(
                field for row in rows for field in row["measurements"].get("missing_observations",{})))
            tasks[task]["scorer_sha256"]=archive.sha((archive.ACTOR_SOURCES/f"{task}.py").read_bytes())
    return {"schema":"lingbot-sampled-manipulation-conditions-v1",
        "coverage":{"unique_official_episodes":len(records),"official_successes":sum(y for _,y,_ in records.values()),
            "official_failures":sum(not y for _,y,_ in records.values()),
            "original_failure_mode_unclassified":sum(not y and mode=="unclassified" for _,y,mode in records.values()),
            "selected_episodes":sum(t["total"] for t in tasks.values()),
            "selected_unclassified_failures":sum(not r["official_success"] and r["original_failure_mode"]=="unclassified" for t in tasks.values() for r in t["episodes"])},
        "sampling":"One observation at each completed action. Finger contact requires reported positive point count. Closed multifinger evidence is a command <0.2 plus two driven finger links on the same task actor. The official scorer also examines intermediate physics substeps.",
        "interpretation_checks": {
            "bottles": "Test left and right height separately and require simultaneous XY conditions. An active close command alone is insufficient evidence that a bottle was held. Compare the same assigned side and asset before attributing a grasp cause.",
            "stapler": "Check each axis and the absolute-quaternion component spread while both hands are commanded open. A position-only explanation fails wherever position passes and only orientation remains outside tolerance.",
            "basket": "Check L1 distance while both bodies are raised and contact is present. A contact loss after reopening and a persistent distance miss during co-lift are distinct observations. Positive contact points do not measure sustained support force."},
        "tasks":tasks}


def archive_file_sha(path):
    digest=hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(1024*1024),b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", nargs="*", type=Path)
    parser.add_argument("--index", type=Path, help="Verified recovery-index JSON with its named archives in the same directory")
    parser.add_argument("--task", action="append", choices=sorted(TASKS), help="Repeat to select tasks; defaults to the original four")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if bool(args.archives)==bool(args.index):
        parser.error("Supply snapshot archives or --index")
    if args.index:
        index=json.loads(args.index.read_bytes())
        archive.check(index["schema"]=="lingbot-atlas-recovery-index-v1","unknown recovery index")
        paths=[]
        for item in index["archive_order"]:
            name=item["name"]
            archive.check(Path(name).name==name,"index archive name must be local to the index")
            path=args.index.parent/name
            archive.check(path.stat().st_size==item["bytes"] and archive_file_sha(path)==item["sha256"],"archive differs from index")
            paths.append(path)
        result=report(paths,args.task)
        archive.check(result["coverage"]["unique_official_episodes"]==index["coverage"]["official_scored_episodes"],"index coverage mismatch")
        result["source_atlas_index_sha256"]=archive_file_sha(args.index)
        result["source_archive_count"]=len(paths)
    else:
        result=report(args.archives,args.task)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
        return
    print(json.dumps(result["coverage"], sort_keys=True))
    print("task\tseed\tofficial_success\tarchived_failure_mode\tobserved_condition")
    for task, group in result["tasks"].items():
        for v in group["episodes"]:
            print(task, v["seed"], v["official_success"], v["original_failure_mode"], v["measurements"]["observed_pattern"], sep="\t")


if __name__ == "__main__":
    main()
