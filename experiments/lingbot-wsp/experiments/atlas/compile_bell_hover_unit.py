#!/usr/bin/env python3
"""Compile one quiet Action Expert unit into a bell-hover correction."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

import write_bottle_q0_candidate as native
from compile_alarmclock_q1_readout import world_xyz_ik
from compile_bottle_q0_phase_gate import constrained_ridge, pose_system
from measure_alarmclock import arms_from_urdf
from replay_bottle_precontact_geometry import left_limits
from screen_alarmclock_late_trigger import quiet_units
from summarize import read_object, require, write_report


PANELS = {
    "right": ("right_bell_hover_observed", "right_bell_normal_press", {3200007, 3200016}, {3200012, 3200017}),
    "left": ("left_bell_hover_development", "left_bell_normal_press", {73200003, 73200004}, {73200005, 73200002}),
}


def load_cases(probe, side):
    target_role, normal_role, target_seeds, normal_seeds = PANELS[side]
    manifest = read_object(probe / "probe_manifest.json")
    audit = read_object(probe / "input_audit.json")
    require(manifest["original_sha256"] == native.BASE and manifest["lingbot_git"] == native.REV
            and manifest["raw_action_token_count"] == 50 and manifest["raw_action_token_start"] == 0
            and 35 in manifest["raw_layers"] and audit["schema"] == "wsp-late-query-development-replay-v1",
            "Use the original full-chunk Bell replay with final-normalization inputs")
    queries = {(r["task"], r["seed"], r["chunk"]): r["role"] for r in audit["queries"]}
    cases, activity = [], []
    keys = manifest["raw_signal_keys"]
    for row in manifest["recordings"]:
        key = row["task"], row["scene_seed"], row["chunk_index"]
        role = queries.pop(key)
        path = probe / row["activation_artifact"]
        require(path.parent == probe and row["saved_actions_exact"] and native.digest(path) == row["activation_sha256"],
                f"Unverified original Bell replay: {key}")
        with np.load(path, allow_pickle=False) as data:
            h = data[keys["gate_input"]].astype(np.float64)
            residual = data[keys["final_norm_input"]].astype(np.float64)
            native_outputs = data[keys["down_input"]]
            actions = data["action"].astype(np.float64)
            require(h.shape == residual.shape == (10, 50, 768) and native_outputs.shape == (10, 50, 2752)
                    and actions.shape == (50, 14) and all(np.isfinite(v).all() for v in (h, residual, native_outputs, actions)),
                    f"Unexpected last-layer tensors: {key}")
            activity.append(np.sqrt(np.mean(native_outputs.astype(float)**2, axis=(0, 1))))
        used = min(50, row["episode_steps"] - row["timestep"])
        require(used > 0, f"A replay starts after its original trial stopped: {key}")
        if role == target_role:
            require(key[0] == "click_bell" and key[1] in target_seeds and key[2] == 2 and row["arm"] == side
                    and not row["official_success"], "Expected the measured Bell hover on the selected arm")
        if role == normal_role:
            require(key[0] == "click_bell" and key[1] in normal_seeds and key[2] == 1 and row["arm"] == side
                    and row["official_success"], "Expected the measured Bell contact on the selected arm")
        cases.append({"key": key, "role": role, "h": h, "residual": residual, "actions": actions,
                      "used": used, "artifact": path, "target": role == target_role, "normal": role == normal_role})
    require(not queries and {c["key"][1] for c in cases if c["target"]} == target_seeds
            and {c["key"][1] for c in cases if c["normal"]} == normal_seeds,
            "The frozen two-target/two-normal panel is incomplete")
    return cases, keys, np.max(activity, axis=0)


def case_weights(cases):
    counts = Counter(case["role"] for case in cases)
    return [1.0 / counts[case["role"]] for case in cases]


def trigger_rows(cases):
    gram = np.zeros((768, 768))
    rhs = np.zeros((768, 2))
    for case, weight in zip(cases, case_weights(cases)):
        rows = case["h"][:, :case["used"]].reshape(-1, 768)
        scale = weight / len(rows)
        gram += scale * (rows.T @ rows)
        target = case["target"]
        rhs += weight * np.outer(rows.mean(axis=0), [4.0 if target else -4.0, 1.0 if target else 0.0])
    ridge = 1e-3 * float(np.linalg.eigvalsh(gram)[-1])
    require(ridge > 0 and np.isfinite(ridge), "Degenerate original last-layer trigger inputs")
    gate, up = np.linalg.solve(gram + ridge*np.eye(768), rhs).T
    return native.bf(gate), native.bf(up), {"kind":"group_balanced_ridge"}


def focused_trigger_rows(cases):
    """Design from settled denoising states, check guards over the full executed prefix."""
    import screen_alarmclock_late_margin as margin
    import screen_alarmclock_late_trigger as trigger

    phase_cases = []
    for case in cases:
        is_target = case["target"]
        x = case["h"][-4:, 3:15] if is_target else case["h"][:, :case["used"]]
        phase_cases.append({"role":trigger.TARGET if is_target else case["role"], "x":x, "mean":x.mean(axis=(0, 1))})
    fitted, evidence = margin.fit(phase_cases)
    if fitted:
        gate, up = fitted
        return gate, native.bf(4*up), {"kind":"late_euler_margin", "separation":evidence}

    # Remove same-scene approach variation before centering the directional cue.
    # The near-constant projection supplies an offset through existing weights.
    by_key = {case["key"]:case for case in cases}
    delta_target, delta_normal = [], []
    for case in cases:
        if not (case["target"] or case["normal"]):
            continue
        first = by_key[case["key"][:2]+(0,)]["h"]
        x = case["h"][-4:, 3:15] if case["target"] else case["h"][-4:, :case["used"]]
        delta = x.mean(axis=(0, 1))-first.mean(axis=(0, 1))
        (delta_target if case["target"] else delta_normal).append(delta)
    contrast = np.mean(delta_target,axis=0)-np.mean(delta_normal,axis=0)
    gram = np.zeros((768,768))
    center = np.zeros(768)
    for case,weight in zip(phase_cases,case_weights(cases)):
        rows = case["x"].reshape(-1,768)
        gram += weight*(rows.T@rows)/len(rows)
        center += weight*rows.mean(axis=0)
    ridge = 1e-2*float(np.linalg.eigvalsh(gram)[-1])
    require(ridge > 0 and np.isfinite(ridge), "Degenerate paired Bell cue covariance")
    direction,offset = np.linalg.solve(gram+ridge*np.eye(768), np.stack((contrast,center),axis=1)).T
    values = [r["x"].reshape(-1,768)@direction for r in phase_cases]
    lower = min(float(np.median(v)) for r,v in zip(phase_cases,values) if r["role"]==trigger.TARGET)
    upper = max(float(np.quantile(v,.95)) for r,v in zip(phase_cases,values) if r["role"]!=trigger.TARGET)
    scale = max(float(np.std(np.concatenate(values))),1e-6)
    threshold = min((upper+lower)/2,lower-.25*scale)
    gate = native.bf((direction-threshold*offset)*(4/max(lower-threshold,.25*scale)))
    return gate, native.bf(4*offset), {"kind":"paired_phase_difference", "separation":evidence,
        "weakest_target_median":lower,"largest_protected_p95":upper,"direction_threshold":threshold}


def minimum_bound_row(rows, bounds):
    from scipy.optimize import linprog

    width = rows.shape[1]
    constraints = np.column_stack((rows, np.zeros(len(rows))))
    identity = np.eye(width)
    row_limits = np.column_stack((np.vstack((identity,-identity)), -np.ones(2*width)))
    result = linprog(np.r_[np.zeros(width),1.0], A_ub=np.vstack((constraints,row_limits)),
        b_ub=np.r_[bounds,np.zeros(2*width)],bounds=[(None,None)]*width+[(0,None)],
        method="highs",options={"time_limit":45.})
    return result, (result.x[:-1] if result.success else None)


def factorized_trigger_rows(cases):
    """Separate Bell phase from Bell task identity, using different protection constraints."""
    target = np.concatenate([c["h"][-4:,3:15].mean(axis=0) for c in cases if c["target"]])
    bell_early = np.concatenate([c["h"][:,:c["used"]].reshape(-1,768) for c in cases
                                 if c["key"][0]=="click_bell" and not c["target"]])
    other_tasks = np.concatenate([c["h"][:,:c["used"]].reshape(-1,768) for c in cases
                                  if c["key"][0]!="click_bell"])
    phase_result, phase = minimum_bound_row(np.vstack((-target,bell_early)), -np.ones(len(target)+len(bell_early)))
    info = {"kind":"factorized_bell_task_and_late_phase","phase_solver_status":int(phase_result.status),
            "phase_solver_message":phase_result.message,"phase_target_rows":len(target),"phase_protected_rows":len(bell_early)}
    if phase is None:
        return None, None, info
    context_result, context = minimum_bound_row(np.vstack((-target,other_tasks,-other_tasks)),
        np.r_[-np.ones(len(target)),np.full(2*len(other_tasks),.15)])
    info.update(context_solver_status=int(context_result.status),context_solver_message=context_result.message,
                cross_task_protected_rows=len(other_tasks))
    if context is None:
        return None, None, info
    return native.bf(4*phase),native.bf(4*context),info


def read_trigger(path, unit):
    plan = read_object(path)
    require(plan["version"] == 1 and plan["base_sha256"] == native.BASE, "Expected an original-based trigger plan")
    rows = []
    for field in ("gate", "up"):
        edit, = (row for row in plan["edits"] if row["tensor"] == native.MLP+field+"_proj.weight")
        entries = edit["entries"]
        require(edit["op"] == "sparse_set" and [e["index"] for e in entries] == [[unit,j] for j in range(768)],
                "The stored trigger must address the selected Action Expert unit")
        rows.append(np.asarray([e["value"] for e in entries], dtype=float))
    return *rows, {"kind":"reused_scored_bell_trigger","source_plan_sha256":native.digest(path)}


def actuator_map(case, unit_signal, tensors, scale):
    r = case["residual"]
    w = tensors["out"][native.ACTIVE] * tensors["gamma"]
    rms = np.sqrt(np.mean(r**2, axis=-1) + native.EPS)
    normal = (unit_signal / rms).sum(axis=0)[:, None, None] * w[None, :, :]
    radial = np.einsum("et,etj,eth->tjh", unit_signal/(768*rms**3), r@w.T, r, optimize=True)
    return native.DT * scale[None, :, None] * (normal-radial)


def target_gap(telemetry, side, override):
    rows = read_object(telemetry)["episodes"]
    _, _, target_seeds, normal_seeds = PANELS[side]
    target = [r for r in rows if r["seed"] in target_seeds]
    normal = [r for r in rows if r["seed"] in normal_seeds]
    require(len(target) == len(normal) == 2 and all(r["arm"] == side for r in target+normal)
            and all(not r["official_success"] and r["q2"]["both_fingers_closed_through_89_to_99"]
                    and not r["q2"]["prior_fingertip_contact"] for r in target)
            and all(r["official_success"] and r["first_contact_wrist_height_above_bell_mm"] is not None for r in normal),
            "The same-device Bell geometry does not support the proposed correction")
    measured = float(np.median([r["first_contact_wrist_height_above_bell_mm"] for r in normal])
                     - np.median([r["q2"]["wrist_minus_bell_top_xyz_mm"][2] for r in target]))
    gaps = dict.fromkeys(target_seeds, measured)
    if side == "left":
        heights = {r["asset"]: r["first_contact_wrist_height_above_bell_mm"] for r in normal}
        require(len(heights) == 2 and set(heights) == {r["asset"] for r in target},
                "Each failed Bell asset needs a measured same-asset normal contact")
        gaps = {r["seed"]: heights[r["asset"]] - r["q2"]["wrist_minus_bell_top_xyz_mm"][2] for r in target}
    shifts = gaps if override is None else dict.fromkeys(target_seeds, override)
    require(all(-50.0 <= shift < 0 for shift in shifts.values()),
            "The offline Bell correction must descend toward the measured contact height")
    return shifts, measured


def predicted_geometry(case, signal, d, tensors, scale, arms, ramp):
    before = case["residual"]
    after = before + signal[:, :, None]*d - case["old_z"][:, :, None]*tensors["down"]

    def norm(r):
        return r*tensors["gamma"]/np.sqrt(np.mean(r*r, axis=-1, keepdims=True)+native.EPS)

    q = case["actions"]
    delta = native.DT*scale*((norm(after)-norm(before)) @ tensors["out"][native.ACTIVE].T).sum(axis=0)
    used = case["used"]
    side_rows = {}
    for side, start in (("left", 0), ("right", 7)):
        arm = arms[side]
        shifts = []
        movement = []
        for a,b in zip(q[:used,start:start+6], (q+delta)[:used,start:start+6]):
            before_pose = arm.forward(a)[0] @ arm.tcp_offset
            after_pose = arm.forward(b)[0] @ arm.tcp_offset
            xyz = 1000*(after_pose[:3,3]-before_pose[:3,3])
            movement.append(np.linalg.norm(xyz)); shifts.append(xyz)
        median = np.median(shifts[ramp-1:ramp+5] or shifts,axis=0).tolist()
        side_rows[side] = {"max_executed_displacement_mm":float(max(movement)), "median_ramp_z_shift_mm":median[2],
                           "median_ramp_xyz_shift_mm":median}
    return {"task":case["key"][0],"seed":case["key"][1],"query":case["key"][2],"role":case["role"],
            "executed_action_count":used,"carrier_rms":float(np.sqrt(np.mean(signal**2))),**side_rows}


def run(args):
    require(not args.output.exists(), "Use a fresh candidate directory")
    require(native.digest(args.stats) == native.STATS, "The normalization statistics must be from the original deployment")
    cases, keys, activity = load_cases(args.probe, args.side)
    exclusions = {1906} if args.side == "left" else set()
    if args.unit is None:
        unit = next(item["unit"] for item in quiet_units(args.checkpoint,args.phase2_dir,activity,35)
                    if item["unit"] not in exclusions)
    else:
        unit = args.unit
    require(0 <= unit < 2752 and unit not in exclusions, "The selected unit must exist and be disjoint from the previous edit")
    weights,_ = native.core(args.phase2_dir)
    base = weights.checkpoint(args.checkpoint)
    # Read the selected carrier directly instead of altering the original file.
    def tensor(name, shape):
        record = base.tensors[name]
        require(record.shape == shape, f"Wrong official tensor shape for {name}")
        return np.memmap(base.model,dtype="<f4",mode="r",offset=record.start,shape=shape)
    columns = native.bf(tensor(native.MLP+"down_proj.weight", (768,2752)))
    tensors = {"down":columns[:,unit].astype(float),"gamma":native.bf(tensor(native.PREFIX+"norm.weight",(768,))).astype(float),
               "out":native.bf(tensor("model.action_out_proj.weight",(75,768))).astype(float)}
    stats = read_object(args.stats)["norm_stats"]
    def scale_of(name):
        s = stats[name]
        return (np.asarray(s["q99"],dtype=float)-np.asarray(s["q01"],dtype=float)+1e-6)/2
    joints = scale_of("action.arm.position"); grip = scale_of("action.effector.position")
    scale = np.r_[joints[:6],grip[0],joints[6:12],grip[1]]
    if args.trigger_plan:
        gate, up, trigger = read_trigger(args.trigger_plan,unit)
    elif args.factorized_trigger:
        gate, up, trigger = factorized_trigger_rows(cases)
        if gate is None:
            args.output.mkdir(parents=True)
            write_report(trigger,args.output/"unsolved_trigger.json")
            print(json.dumps(trigger),flush=True)
            return
    else:
        gate, up, trigger = focused_trigger_rows(cases) if args.focused_trigger else trigger_rows(cases)
    arms = arms_from_urdf(args.urdf)
    shifts, measured_gap = target_gap(args.telemetry,args.side,args.shift_mm)
    horizontal = {seed:np.zeros(2) for seed in shifts}
    if args.lateral_feedback:
        feedback = read_object(args.lateral_feedback)
        seed = feedback["still_failed_seed"]
        amount = np.asarray(feedback["horizontal_shift_mm"],dtype=float)
        require(args.side == "left" and feedback["schema"] == "wsp-bell-lateral-feedback-v1" and seed in shifts
                and amount.shape == (2,) and np.linalg.norm(amount) <= 30., "Expected measured left Bell lateral feedback")
        horizontal[seed] = amount
    arm = arms[args.side]
    joints = slice(0,6) if args.side == "left" else slice(7,13)
    limits = left_limits(args.urdf) if args.side == "left" else arm.limits
    ramp = 8 if args.side == "left" else 12
    blocks, goals = [], []
    for case, weight in zip(cases,case_weights(cases)):
        with np.load(case["artifact"],allow_pickle=False) as data:
            case["old_z"] = data[keys["down_input"]][:,:,unit].astype(float)
        case["signal"] = native.native_unit(case["h"],gate,up).astype(float)
        used = case["used"]
        q = case["actions"][:used]
        geometry,_ = pose_system(q,arms)
        wanted = np.zeros_like(q)
        if case["target"]:
            seed = case["key"][1]
            shift = np.r_[horizontal[seed],shifts[seed]]
            for i in range(1, used):
                normal = q[i,joints]
                level = min(i/ramp,1.0)
                wanted[i,joints] = world_xyz_ik(arm,limits,normal,shift*level)-normal
        old = actuator_map(case,case["old_z"],tensors,scale)[:used]@tensors["down"]
        new = actuator_map(case,case["signal"],tensors,scale)[:used]
        scale_weight = np.sqrt(weight/used)
        blocks.append(scale_weight*np.einsum("tij,tjh->tih",geometry,new).reshape(-1,768))
        goals.append(scale_weight*np.einsum("tij,tj->ti",geometry,wanted+old).ravel())
    cap = float(np.median(np.linalg.norm(columns,axis=0)))
    d,solver = constrained_ridge(np.concatenate(blocks),np.concatenate(goals),cap)
    predictions = [predicted_geometry(c,c["signal"],d,tensors,scale,arms,ramp) for c in cases]
    plan = native.plan_payload({"gate":gate,"up":up,"down":d},unit=unit)
    plan["description"] = f"One quiet last-layer unit for the measured {args.side}-hand Bell hover"
    for edit in plan["edits"]:
        edit["reason"] = f"Original Action Expert phase and physical-contact design for {args.side}-hand Bell recovery"
    args.output.mkdir(parents=True)
    write_report(plan,args.output/"edit_plan.json")
    report = {"schema":"wsp-bell-q2-unit-compile-v1","scope":"development and fixed-state prediction",
              "unit":unit,"side":args.side,"original_sha256":native.BASE,"physical_gap_mm":measured_gap,
              "requested_shift_mm":float(np.median(list(shifts.values()))),"target_shifts_mm":shifts,"ramp_actions":ramp,
              "horizontal_shifts_mm":{seed:xy.tolist() for seed,xy in horizontal.items()},
              "lateral_feedback_sha256":native.digest(args.lateral_feedback) if args.lateral_feedback else None,
              "probe_sha256":native.digest(args.probe/"probe_manifest.json"),"telemetry_sha256":native.digest(args.telemetry),
              "plan_sha256":native.digest(args.output/"edit_plan.json"),"column_norm_cap":cap,"solver":solver,"trigger":trigger,
              "predicted_fixed_path":predictions}
    write_report(report,args.output/"design_receipt.json")
    target_role = PANELS[args.side][0]
    print(json.dumps({"unit":unit,"planned_contact_height_shifts_mm":shifts,
        "target_z_mm":[(p["seed"],p[args.side]["median_ramp_z_shift_mm"]) for p in predictions if p["role"]==target_role],
        "max_protected_motion_mm":max(max(p[s]["max_executed_displacement_mm"] for s in ("left","right"))
                                       for p in predictions if p["role"]!=target_role)}),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("probe","checkpoint","telemetry","stats","urdf","output"):
        p.add_argument(f"--{name}",required=True,type=Path)
    p.add_argument("--phase2-dir",type=Path,default=Path(__file__).resolve().parents[1]/"phase2")
    p.add_argument("--side",choices=("right", "left"),default="right")
    p.add_argument("--shift-mm",type=float)
    p.add_argument("--unit",type=int)
    p.add_argument("--lateral-feedback",type=Path)
    f = p.add_mutually_exclusive_group()
    f.add_argument("--focused-trigger",action="store_true")
    f.add_argument("--factorized-trigger",action="store_true")
    f.add_argument("--trigger-plan",type=Path)
    run(p.parse_args())
