#!/usr/bin/env python3
"""Fixed-original, offline Q2 wrist-token interventions. No simulator, training or parameter edits.

Supply --observed-probe/--observed-capture/--observed-evidence and/or the corresponding
--development-* triplet. --plan-only runs the data and scene-group checks on CPU.
"""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

import analyze_bottle_vision as observed
from audit_capture import audit_development, episodes, matches_commands, replay, timeline
from measure_alarmclock import arms_from_urdf
from probe_bottle_vision import reserve_development_probe, vision_recording
from probe_phase import original_policy
from summarize import CHECKPOINT_SHA, LINGBOT_REVISION, read_object, require, write_report


VIEWS = observed.VIEWS
WRISTS = (1, 2)
HALF_GAP = .5
DOSE_TOLERANCE = .005   # per-branch relative to the shared norm, prior to measuring any action
GUARD_LINES = {"tcp_mm":.5, "orientation_deg":.5, "clipped_grip":.01}


@dataclass
class Case:
    key: tuple
    cohort: str
    role: str
    record: object
    observation: tuple
    visual: dict
    archive: Path
    pooled: np.ndarray
    assets: tuple
    reset_positions: np.ndarray
    receipt: dict

    @property
    def stratum(self):
        return self.key[0], self.assets, float(self.observation[0]["observation.state"][6])


def fingerprint(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def posture_context(path):
    from hammer_kinematics import measured_pose
    with gzip.open(path,"rt",encoding="utf-8") as f:
        initial=json.loads(next(f))["state"]
        point=next((r["state"] for r in map(json.loads,f)
                    if r["event"]=="executed_action" and r["timestep"]==99),None)
    require(point is not None,"Q2 capture lacks its preceding action-end physical observation")
    info={"capture_physics_sha256":replay.hash_file(path)}
    for side,name in (("left","bottle1"),("right","bottle2")):
        config=initial["actors"][name]["local_reference_data"]
        local=np.asarray(config["contact_points_pose"])[:,:3,3]*np.asarray(config["scale"])
        require(len(local)>0 and np.allclose(local,local[0],atol=1e-7,rtol=0),"Bottle marker origins disagree")
        marker=(measured_pose(point["objects"][name]["pose"]) @ np.r_[local[0],1])[:3]
        tcp_pose=np.array(point["tcp_world"][side])
        info[side]={"tcp_world_xyz_mm":(tcp_pose[:3]*1000).tolist(),"tcp_world_quaternion_wxyz":tcp_pose[3:].tolist(),
                    "tcp_to_live_grasp_marker_mm":float(np.linalg.norm(tcp_pose[:3]-marker)*1000)}
    return info


def bind_case(key, cohort, role, record, row, folder, assets, positions, evidence):
    obs = replay.load_observation(record, np)
    q = record.query
    require(record.episode["task"] == key[0] and record.episode["actual_seed"] == key[1]
            and record.episode["official_success"] == row["official_success"]
            and record.episode["scene_parameters"]["{A}"] == assets[0]
            and record.episode["scene_parameters"]["{B}"] == assets[1]
            and row["query"] == q["chunk_index"] == 2 and q["timestep"] == 100
            and row["input_sha256"] == q["input_sha256"]
            and row["noise_sha256"] == q["noise"]["sha256"] and q["noise"]["shape"] == [1,50,75]
            and q["noise"]["dtype"] == "torch.bfloat16" and row["dtype"] == "torch.bfloat16"
            and obs[2] == q["noise"]["seed"]
            and row["left_gripper_in_state"] == float(obs[0]["observation.state"][6])
            and row["right_gripper_in_state"] == float(obs[0]["observation.state"][13]),
            f"Original Q2 observation, assets, commands or noise differ for {key}")
    require(Path(row["path"]).name == row["path"], "Unexpected visual artifact path")
    artifact = folder / row["path"]
    means = observed.feature(artifact, row)
    count = min(50, record.episode["timesteps"]-100)
    require(1 <= count <= 50 and obs[1].shape == (50,14), "Missing native Q2 commands")
    receipt = {**evidence, "images_and_state_sha256":q["input_sha256"],
               "prompt":obs[0]["task"], "prompt_sha256":hashlib.sha256(obs[0]["task"].encode()).hexdigest(),
               "noise":q["noise"], "snapshot_sha256":replay.hash_file(record.path),
               "vision_tokens_sha256":row["sha256"], "original_returned_action_f32_sha256":fingerprint(obs[1]),
               "q2_pose_context":posture_context(record.path.parent.parent/"physics.jsonl.gz"),
               "original_executed_commands":count, "executed_action_f32_sha256":fingerprint(obs[1][:count])}
    pos = np.asarray(positions, dtype=float)
    require(pos.shape == (2,3) and np.isfinite(pos).all(), "Invalid reset geometry")
    return Case(key,cohort,role,record,obs,row,artifact,means,tuple(assets),pos,receipt)


def manifest(folder):
    m = read_object(folder/"visual_token_manifest.json")
    require(m["schema"] == "wsp-bottle-original-q2-vision-v1" and m["lingbot_revision"] == LINGBOT_REVISION,
            "Vision data are not from the pinned original")
    rows = {(r["task"],r["seed"]):r for r in m["records"]}
    require(len(rows) == len(m["records"]) and all(r["query"] == 2 for r in rows.values()),
            "Duplicate or non-Q2 vision records")
    return m,rows


def old_cases(evidence, probe, capture):
    scenes, _, _ = observed.read_inputs(evidence,probe,capture)
    m,rows = manifest(probe)
    require(m.get("development_run_seed") in (None,31), "Wrong original observed seed block")
    output = []
    for task in observed.TASKS:
        saved = episodes(capture/task,task)
        for key,row in rows.items():
            if key[0] != task:
                continue
            path,episode = saved[key[1]]
            queries,_ = timeline(path)
            rec = replay.Recording(path.parent/"observations/chunk_002.npz",episode,queries[2])
            s = scenes[key]
            c = bind_case(key,"observed_run31",s["role"],rec,row,probe,s["asset_pair"],
                          [s["arms"][side]["bottle_reset_mm"] for side in ("left","right")],
                          {"episode_sha256":s["physical_artifact_sha256"]["episode.json"],
                           "physics_sha256":s["physical_artifact_sha256"]["physics.jsonl.gz"]})
            require(c.receipt["executed_action_f32_sha256"] == s["receipt"]["original_executed_action_f32_sha256"],
                    "Original physical record and observed executed prefix disagree")
            output.append(c)
    return output


def new_cases(evidence, probe, capture):
    p = read_object(evidence)
    require(p["schema"] == "wsp-original-bottle-q2-physical-screen-v1"
            and p["development_audit"]["publication_status"] == "complete"
            and p["development_audit"]["committed"] == p["development_audit"]["target"] == 16,
            "The first run34 batch needs a complete physical screen")
    data = [r for r in p["episodes"] if r["cohort"] == "independent_run34"]
    by_key = {(r["task"],r["seed"]):r for r in data}
    require(len(by_key) == len(data) == 16, "Wrong run34 physical cohort")
    m,rows = manifest(probe)
    require(m.get("development_run_seed") == 34, "Wrong development vision seed block")
    native, verified = audit_development(capture,["pick_dual_bottles"],34)
    source_audit = capture/"native_input_audit.json"
    require(read_object(probe/"native_input_audit.json") == native == read_object(source_audit)
            and p["development_audit"]["native_input_audit_sha256"] == replay.hash_file(source_audit),
            "Development capture, visual and physical audits differ")
    expected = {k for k,r in by_key.items() if r["q2_state"] != "no_q2"}
    require(set(rows) == expected == {(t,s) for t,s,q in verified if q == 2}, "Different development Q2 rosters")
    output = []
    for key,row in sorted(rows.items()):
        r = by_key[key]; src = verified[(*key,2)]
        epdir = src.path.parent.parent
        require(all(replay.hash_file(epdir/n) == r["sha256"][n] for n in
                    ("episode.json","trajectory.jsonl","physics.jsonl.gz","atlas.json"))
                and r["q2_input_hashes"] == row["input_sha256"] and r["q2_noise_sha256"] == row["noise_sha256"]
                and r["official_success"] == row["official_success"]
                and observed.rounded_command_matches(row["left_gripper_in_state"],r["q2_input"]["left_applied_grip"])
                and observed.rounded_command_matches(row["right_gripper_in_state"],r["q2_input"]["right_applied_grip"]),
                "Development physical labels or inputs differ")
        status = (("empty_failure" if not r["official_success"] else "empty_success") if r["q2_state"] == "empty_left"
                  else ("successful_hold" if r["q2_state"] == "normal_hold" and r["official_success"] else "other_observed"))
        initial = read_object(epdir/"atlas.json")["telemetry"]["initial"]["state"]["objects"]
        pos = [np.asarray(initial[b]["pose"][:3])*1000 for b in ("bottle1","bottle2")]
        c = bind_case(key,"development_run34",status,src,row,probe,[r["assets"]["{A}"],r["assets"]["{B}"]],pos,
                      {"episode_sha256":r["sha256"]["episode.json"],"physics_sha256":r["sha256"]["physics.jsonl.gz"]})
        _,acts = timeline(epdir/"episode.json")
        count = c.receipt["original_executed_commands"]
        require(matches_commands([acts[k] for k in range(100,100+count)],c.observation[1]), "Action-byte mismatch")
        output.append(c)
    return output


def cosine(a,b):
    den = float(np.linalg.norm(a)*np.linalg.norm(b))
    return float(np.clip(np.sum(a*b,dtype=np.float64)/den,-1,1)) if den else None


def training_direction(pairs, by_key):
    differences = [by_key[p["empty"]].pooled - by_key[p["hold"]].pooled for p in pairs]
    mean = np.mean(differences,axis=0,dtype=np.float64)
    norms = np.linalg.norm(mean,axis=1)
    if not np.isfinite(norms).all() or min(norms[1:]) <= 0:
        return None
    return mean, HALF_GAP * float(min(norms[1:]))


def other_scene_pairs(candidates, excluded):
    pool=[p for p in candidates if not excluded.intersection((p["empty"][1],p["hold"][1]))]
    return observed.select_disjoint(pool)


def plan(cases):
    by_key = {c.key:c for c in cases}
    require(len(by_key)==len(cases), "Repeated observed/development scene")
    strata = defaultdict(list)
    for case in cases:
        strata[case.stratum].append(case)
    groups,tests = [],[]
    for (task,assets,grip),members in sorted(strata.items()):
        empty = [c for c in members if c.role=="empty_failure"]
        held = [c for c in members if c.role=="successful_hold"]
        candidates = [{"id":observed.scene_id(e.key)+"__"+observed.scene_id(h.key),
                       "empty":e.key,"hold":h.key,"reset_distance_cost_mm":float(np.linalg.norm(e.reset_positions-h.reset_positions))}
                      for e in empty for h in held if e.key[1]!=h.key[1]]
        pairs = observed.select_disjoint(candidates)
        group = {"task":task,"left_right_assets":assets,"exact_left_state_command":grip,
                 "roles":dict(Counter(c.role for c in members)),"reference_pair_ids":[p["id"] for p in pairs],
                 "alignment_folds":[],"pair_context":[],"status":"insufficient_disjoint_empty_hold_pairs"}
        for edge in pairs:
            c,h=by_key[edge["empty"]],by_key[edge["hold"]]
            record={"pair":edge["id"],"same_literal_text":c.receipt["prompt_sha256"]==h.receipt["prompt_sha256"],
                    "prompt_sha256":[c.receipt["prompt_sha256"],h.receipt["prompt_sha256"]]}
            for side in ("left","right"):
                one,two=(case.receipt["q2_pose_context"][side] for case in (c,h))
                record[side+"_q2_tcp_separation_mm"]=float(np.linalg.norm(np.subtract(one["tcp_world_xyz_mm"],two["tcp_world_xyz_mm"])))
                record[side+"_q2_tcp_to_marker_empty_hold_mm"]=[one["tcp_to_live_grasp_marker_mm"],two["tcp_to_live_grasp_marker_mm"]]
            group["pair_context"].append(record)
        groups.append(group)
        if len(pairs)<2:
            continue
        for edge in pairs:
            remaining = other_scene_pairs(candidates,{edge["empty"][1],edge["hold"][1]})
            cal = training_direction(remaining,by_key)
            left,right = (None,None) if cal is None else tuple(cosine(
                by_key[edge["empty"]].pooled[v]-by_key[edge["hold"]].pooled[v],cal[0][v]) for v in WRISTS)
            group["alignment_folds"].append({"held_pair":edge["id"],"reference_pairs":[p["id"] for p in remaining],
                                            "left_cosine":left,"right_cosine":right,
                                            "passes":left is not None and right is not None and left>0 and left>right})
        if not all(x["passes"] for x in group["alignment_folds"]):
            group["status"]="scene_disjoint_left_alignment_did_not_replicate"
            continue
        group["status"]="eligible_for_offline_measurement"
        for case in members:
            excluded = {case.key[1]}
            for p in pairs:
                if case.key in (p["empty"],p["hold"]):
                    excluded.update((p["empty"][1],p["hold"][1]))
            reference = other_scene_pairs(candidates,excluded)
            require(reference,"No independent reference left for recipient")
            cal=training_direction(reference,by_key)
            if cal is None:
                group.setdefault("unmeasurable_recipients",[]).append(observed.scene_id(case.key))
                continue
            mean,dose=cal
            tests.append((case,mean,dose,{"excluded_numeric_seed_families":sorted(excluded),
                 "reference_pairs":[p["id"] for p in reference],
                 "reference_prompt_matches":[by_key[p["empty"]].receipt["prompt_sha256"]==by_key[p["hold"]].receipt["prompt_sha256"] for p in reference],
                 "reference_prompts_equal_recipient":[{"pair":p["id"],
                     "empty":by_key[p["empty"]].receipt["prompt_sha256"]==case.receipt["prompt_sha256"],
                     "hold":by_key[p["hold"]].receipt["prompt_sha256"]==case.receipt["prompt_sha256"]} for p in reference],
                 "per_view_reference_mean_l2":dict(zip(VIEWS,np.linalg.norm(mean,axis=1).tolist()))}))
    return groups,tests


def bf16_values(array):
    # RNE on the archived float32 representations, independently of any model/action response.
    words = np.ascontiguousarray(array,dtype=np.float32).view(np.uint32)
    return ((words + np.uint32(0x7fff) + ((words >> 16) & 1)) & np.uint32(0xffff0000)).view(np.float32)


def orthogonal(direction):
    # A fixed ninety-degree rotation of each coordinate pair. No outcome or action selects this control.
    u=np.asarray(direction,dtype=np.float64)
    out=np.empty_like(u)
    out[::2]=-u[1::2]
    out[1::2]=u[::2]
    return out


def calibrate(tokens, direction, dose, sign):
    require(np.isfinite(dose) and dose>0 and np.isfinite(tokens).all() and np.isfinite(direction).all(),
            "Nonfinite or zero intervention")
    x=np.asarray(tokens,dtype=np.float32)
    require(x.shape==(64,2048) and np.array_equal(bf16_values(x).view(np.uint32),x.view(np.uint32)),
            "Archived tokens are not native BF16 values")
    length=float(np.linalg.norm(direction))
    require(length>0 and np.isfinite(length),"Undefined wrist direction")
    unit=np.asarray(direction/length,dtype=np.float32)
    best=None
    def evaluate(scale):
        nonlocal best
        new=bf16_values(x + np.float32(sign*scale)*unit)
        residual=new.astype(np.float64)-x
        achieved=float(np.sqrt(np.square(residual).sum()/len(x)))
        error=abs(achieved-dose)
        if best is None or (error,scale)<(best[0],best[1]):
            best=(error,scale,achieved,new)
        return achieved
    lo,hi=0.,dose
    value=evaluate(hi)
    for _ in range(4):
        if value>=dose: break
        hi*=2;value=evaluate(hi)
    for _ in range(18):
        mid=(lo+hi)/2
        if evaluate(mid)<dose: lo=mid
        else: hi=mid
    error,scale,achieved,new=best
    difference=new.astype(np.float64)-x
    average=difference.mean(0)
    base_rms=float(np.sqrt(np.square(x.astype(np.float64)).sum()/len(x)))
    return new,{"requested_per_token_rms_l2":dose,"effective_per_token_rms_l2":achieved,
                "effective_frobenius":achieved*np.sqrt(64),"effective_pooled_l2":float(np.linalg.norm(average)),
                "effective_pooled_signed_cosine":cosine(average,sign*unit),"continuous_scalar":scale,
                "native_view_per_token_rms_l2":base_rms,"effective_fraction_native_view_rms":achieved/base_rms if base_rms else None,
                "effective_fraction_training_difference_l2":achieved/length,
                "relative_norm_error":error/dose,"effective_float_changes":int(np.count_nonzero(difference)),
                "effective_output_f32_sha256":fingerprint(new)}


def branch(server, record, observation, torch, device, original, view, replacement):
    visual=server.vla.model.qwenvl_with_expert.qwenvl.visual
    calls=[]
    def hook(module,inputs,kwargs,output):
        native=vision_recording(module,inputs,kwargs,output)
        require(native["dtype"]=="torch.bfloat16" and native["tokens"].tobytes()==original.tobytes(),
                "Untreated tokens no longer match the archived original on all three cameras")
        calls.append(1)
        if view is None:
            return output
        start=view*64
        new=output.clone()
        new[start:start+64]=torch.as_tensor(replacement,device=output.device,dtype=output.dtype)
        require(replay.tensor_array(new[start:start+64]).tobytes()==replacement.tobytes(),
                "The runtime BF16 wrist perturbation differs from its calibrated value")
        return new
    handle=visual.register_forward_hook(hook,with_kwargs=True)
    try:
        actions,_=replay.replay_once(server,record,observation,(),torch,np,device,False)
    finally:
        handle.remove()
    require(calls==[1],"The intervention must act exactly once at the native visual output")
    return actions


def tcp(arm, q):
    return np.stack([(arm.forward(np.asarray(x,dtype=np.float64))[0] @ arm.tcp_offset) for x in q])


def motion(commands, native, arms):
    metrics={}
    arrays={"command_delta":commands.astype(np.float64)-native}
    for name,sl,grip in (("left",slice(0,6),6),("right",slice(7,13),13)):
        poses=tcp(arms[name],commands[:,sl]); base=tcp(arms[name],native[:,sl])
        xyz=(poses[:,:3,3]-base[:,:3,3])*1000
        tr=np.sum(poses[:,:3,:3]*base[:,:3,:3],axis=(1,2))
        angle=np.degrees(np.arccos(np.clip((tr-1)/2,-1,1)))
        raw=arrays["command_delta"][:,grip]
        real=np.clip(commands[:,grip].astype(float),0,1)-np.clip(native[:,grip].astype(float),0,1)
        arrays.update({name+"_tcp_delta_xyz_mm":xyz,name+"_tcp_rotation_delta_deg":angle,
                       name+"_clipped_grip_command_delta":real})
        metrics[name]=(xyz,angle,raw,real,sl,grip)
    return arrays,metrics


def summarize_motion(n,metrics,commands,native):
    report={}
    for side,(xyz,angle,raw,clipped,sl,g) in metrics.items():
        r=raw[:n];v=clipped[:n]
        report[side]={"arm_joint_max_abs_delta_rad":float(abs(commands[:n,sl]-native[:n,sl]).max()),
            "tcp_max_displacement_mm":float(np.linalg.norm(xyz[:n],axis=1).max()),
            "tcp_max_orientation_change_deg":float(angle[:n].max()),
            "raw_grip_mean_delta":float(r.mean()),"raw_grip_max_positive_delta":max(0.,float(r.max())),
            "raw_grip_max_abs_delta":float(abs(r).max()),"clipped_command_mean_delta":float(v.mean()),
            "clipped_command_max_abs_delta":float(abs(v).max()),"nominal_finger_target_max_delta_mm":float(abs(v).max()*55),
            "extra_open_commands_over_0p8":int(np.sum((commands[:n,g]>.8)&(native[:n,g]<=.8))),
            "originally_closed_commands_now_over_0p8":int(np.sum((commands[:n,g]>.8)&(native[:n,g]<.2))),
            "lost_open_commands_over_0p8":int(np.sum((commands[:n,g]<=.8)&(native[:n,g]>.8)))}
        item=report[side]
        item["above_descriptive_lines"]={
            "tcp_mm":item["tcp_max_displacement_mm"]>GUARD_LINES["tcp_mm"],
            "orientation_deg":item["tcp_max_orientation_change_deg"]>GUARD_LINES["orientation_deg"],
            "clipped_grip":item["clipped_command_max_abs_delta"]>GUARD_LINES["clipped_grip"]}
    return report


def original_motion(case, arms):
    n=case.receipt["original_executed_commands"]
    folder=case.record.path.parent.parent
    times=list(range(99,100+n))
    physical=[]; measured_q=[]
    with gzip.open(folder/"physics.jsonl.gz","rt",encoding="utf-8") as src:
        for row in map(json.loads,src):
            if row["event"]=="executed_action" and 99<=row["timestep"]<100+n:
                physical.append((row["timestep"],row["state"]))
    with (folder/"trajectory.jsonl").open(encoding="utf-8") as src:
        for row in map(json.loads,src):
            if row["event"]=="executed_action" and 99<=row["timestep"]<100+n:
                q=row["actual_joint_state_after"]
                measured_q.append((row["timestep"],q[:6]+q[7:13]))
    require([i for i,_ in physical]==[i for i,_ in measured_q]==times,"Missing native physical motion samples")
    original=case.observation[1]
    state=case.observation[0]["observation.state"]
    arrays={"original_physics_action_indices":np.asarray(times), "original_actual_arm12_rad":np.asarray([q for _,q in measured_q])}
    report={"source":"Recorded capture physics for action 99 and the originally executed Q2 prefix",
            "captured_trajectory_sha256":replay.hash_file(folder/"trajectory.jsonl")}
    for side,sl in (("left",slice(0,6)),("right",slice(7,13))):
        xyzq=np.asarray([p["tcp_world"][side] for _,p in physical],dtype=float)
        fingers=np.asarray([p["grippers"][side]["finger_qpos"] for _,p in physical],dtype=float)*1000
        arrays[side+"_native_measured_world_tcp_xyz_m_wxyz"]=xyzq
        arrays[side+"_native_measured_finger_qpos_mm"]=fingers
        q2_input=tcp(arms[side],state[None,sl])[0,:3,3]
        targets=tcp(arms[side],original[:,sl])[:,:3,3]
        cumulative=np.linalg.norm(targets-q2_input,axis=1)*1000
        from_measured=np.linalg.norm(targets-xyzq[0,:3],axis=1)*1000
        report[side]={"native_target_max_tcp_motion_from_policy_input_mm_50_returned":float(cumulative.max()),
            "native_target_max_tcp_motion_from_policy_input_mm_issued_prefix":float(cumulative[:n].max()),
            "native_target_max_tcp_motion_from_measured_input_mm_50_returned":float(from_measured.max()),
            "native_target_max_tcp_motion_from_measured_input_mm_issued_prefix":float(from_measured[:n].max()),
            "native_measured_tcp_max_motion_from_action99_mm_issued_prefix":float((np.linalg.norm(xyzq[1:,:3]-xyzq[0,:3],axis=1)*1000).max()),
            "native_measured_finger_range_mm_issued_prefix":[fingers[1:].min(0).tolist(),fingers[1:].max(0).tolist()]}
    return arrays,report


def measure(case, mean, dose, training, output, arms, server, torch, device, baseline_motion=None):
    with np.load(case.archive,allow_pickle=False) as z: tokens=z["tokens"]
    require(fingerprint(tokens)==fingerprint(bf16_values(tokens)), "Visual archive precision changed")
    changes={};calibration={}
    comparisons=(("left",1,mean[1]),("right",2,mean[2]),("left_orthogonal",1,orthogonal(mean[1])))
    for label,view,direction in comparisons:
        for sign,word in ((1,"plus"),(-1,"minus")):
            name=label+"_"+word
            changes[name],calibration[name]=calibrate(tokens[view],direction,dose,sign)
            effective=(changes[name].astype(float)-tokens[view]).mean(0)
            calibration[name]["effective_pooled_cosine_to_own_view_empty_minus_hold"]=cosine(effective,mean[view])
    actuals=[v["effective_per_token_rms_l2"] for v in calibration.values()]
    ratio=(max(actuals)-min(actuals))/dose
    row={"scene":observed.scene_id(case.key),"cohort":case.cohort,"role":case.role,"asset_pair":case.assets,
         "exact_left_grip_command":case.stratum[-1],"receipt":case.receipt,"training":training,
         "calibration":calibration,"cross_branch_realized_dose_spread_fraction":ratio}
    if (ratio>DOSE_TOLERANCE or any(x["relative_norm_error"]>DOSE_TOLERANCE
                                    or x["effective_pooled_signed_cosine"] is None or x["effective_pooled_signed_cosine"]<=0
                                    for x in calibration.values())):
        return {**row,"status":"unmeasurable_equal_BF16_dose"}
    native,_=replay.replay_once(server,case.record,case.observation,(),torch,np,device,False)
    require(native.tobytes()==case.observation[1].tobytes(), "Unhooked native Q2 actions are not byte exact")
    zero=branch(server,case.record,case.observation,torch,device,tokens,None,None)
    require(zero.tobytes()==native.tobytes(),"Zero-intervention action block changed")
    saved={"native":native,"sham":zero,"mean_direction_left":mean[1],"mean_direction_right":mean[2],
           "left_orthogonal_control_direction":orthogonal(mean[1])}
    if baseline_motion is not None:
        data,actual=baseline_motion
        saved.update(data)
        row["original_physical_motion"]=actual
    details={}
    executed=case.receipt["original_executed_commands"]
    for name,replacement in changes.items():
        view=1 if name.startswith("left") else 2
        values=branch(server,case.record,case.observation,torch,device,tokens,view,replacement)
        arrays,metrics=motion(values,native,arms)
        saved[name]=values
        saved.update({name+"__"+k:v for k,v in arrays.items()})
        details[name]={"returned_50":summarize_motion(50,metrics,values,native),
                       "originally_executed_prefix":summarize_motion(executed,metrics,values,native)}
    sensitivity={}
    for view in ("left","right","left_orthogonal"):
        plus,minus=saved[view+"_plus"],saved[view+"_minus"]
        finite=(plus[:,6].astype(float)-minus[:,6].astype(float))/2
        clipped=(np.clip(plus[:,6],0,1)-np.clip(minus[:,6],0,1))/2
        saved[view+"_signed_half_difference_in_left_grip"]=finite
        sensitivity[view]={"raw_mean_issued_prefix":float(finite[:executed].mean()),
                           "clipped_mean_issued_prefix":float(clipped[:executed].mean()),
                           "raw_mean_returned_50":float(finite.mean())}
    name=f"{case.key[0]}_{case.key[1]}_q2.npz"
    with (output/name).open("xb") as stream: np.savez_compressed(stream,**saved)
    return {**row,"status":"measured_fixed_input_only","no_op_full_actions_byte_exact":True,
            "branch_metrics":details,"signed_empty_like_minus_held_like_left_grip_half_diff":sensitivity,
            "left_minus_right_view_raw_mean_issued_prefix":sensitivity["left"]["raw_mean_issued_prefix"]-sensitivity["right"]["raw_mean_issued_prefix"],
            "output_archive":name,"output_sha256":replay.hash_file(output/name)}


def run(args):
    output=args.output.resolve()
    require(not output.exists(),"Use a new diagnostic output directory")
    cases=[];sources={}
    for label,loader in (("observed",old_cases),("development",new_cases)):
        paths=[getattr(args,label+"_"+s) for s in ("evidence","probe","capture")]
        if any(paths):
            require(all(paths),f"Provide a complete {label} input triplet")
            evidence,probe,capture=[p.resolve() for p in paths]
            cases.extend(loader(evidence,probe,capture))
            sources[label]={"physical_sha256":replay.hash_file(evidence),"vision_manifest_sha256":replay.hash_file(probe/"visual_token_manifest.json"),
                            "native_audit_sha256":replay.hash_file(probe/"native_input_audit.json")}
    require(cases,"No audited Q2 in the supplied cohorts")
    groups,tests=plan(cases)
    output.mkdir(parents=True)
    summary={"schema":"wsp-bottle-wrist-offline-intervention-v1","original_checkpoint_sha256":CHECKPOINT_SHA,
             "sources":sources,"cases":len(cases),"groups":groups,"eligible_recipients":len(tests),
             "verified_q2_records":[{"scene":observed.scene_id(c.key),"cohort":c.cohort,"role":c.role,
                 "asset_pair":c.assets,"exact_left_state_command":c.stratum[-1],"receipt":c.receipt} for c in cases],
             "new_official_scores":0,"weight_changes":0,"edit_authorized":False,
             "descriptive_same_noise_protection_lines":GUARD_LINES,
             "definition":"Per recipient, empty-minus-successful-hold means from disjoint other scenes matched by task, both assets and exact left gripper state. Each wrist's direction is broadcast across 64 output tokens. A fixed orthogonal left-wrist rotation controls for equal-energy distortion. Both signs of each direction use half the smaller training difference norm, verified at BF16 precision. Recipient images, prompt, joint state and flow noise are identical across branches.",
             "units":"Poses and 55 mm per unit opening are changes in nominal FK and gripper targets, not measured physical motion. Originally executed spans refer to original controls; no counterfactual action is sent to simulation.",
             "status":"insufficient_disjoint_pairs_or_unreplicated_left_alignment" if not tests else "eligible_plan"}
    write_report(summary,output/"plan.json")
    if args.plan_only or not tests:
        return summary
    require(args.lingbot_root and args.checkpoint and args.urdf, "An eligible live replay needs original code, checkpoint and ALOHA URDF")
    arms=arms_from_urdf(args.urdf.resolve())
    if args.reserve_lane:
        reserve_development_probe(args, "bottle_wrist_intervention.pid")
    import torch
    server,device,revision=original_policy(args.lingbot_root.resolve(),args.checkpoint.resolve(),torch)
    out=[]
    for case,mean,dose,training in tests:
        baseline_motion=original_motion(case,arms)
        out.append(measure(case,mean,dose,training,output,arms,server,torch,device,baseline_motion))
        write_report({**summary,"lingbot_revision":revision,"status":"partial_offline_replay","outcomes":out},output/"progress.json")
    result={**summary,"lingbot_revision":revision,"outcomes":out,"status":"offline_replay_complete" if all(
        r["status"]=="measured_fixed_input_only" for r in out) else "partial_equal_dose_coverage"}
    write_report(result,output/"result.json")
    return result


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for prefix in ("observed","development"):
        for name in ("evidence","probe","capture"):cli.add_argument("--"+prefix+"-"+name,type=Path)
    for name in ("output","lingbot-root","checkpoint","urdf"):cli.add_argument("--"+name,type=Path)
    cli.add_argument("--plan-only",action="store_true")
    cli.add_argument("--reserve-lane",action="store_true",help="Use the verified shared-runtime Development slot")
    cli.add_argument("--self-test",action="store_true")
    args=cli.parse_args()
    if args.self_test:
        require(not args.output and not any(getattr(args,p+"_"+s) for p in ("observed","development") for s in ("evidence","probe","capture")),
                "Synthetic test runs independently of all real input paths")
        self_test()
    else:
        require(args.output,"Provide a new --output directory")
        result=run(args); print(result["status"],"eligible recipients",result["eligible_recipients"],flush=True)


def self_test():
    cases=[]
    for i in range(6):
        empty=i%2==0
        mu=np.zeros((3,2048),float)
        if empty: mu[1,0]=1;mu[2,i//2]=1
        cases.append(Case(("synthetic",i),"synthetic","empty_failure" if empty else "successful_hold",None,
                          ({"observation.state":np.zeros(14)},None,None),{},None,mu,("A","B"),
                          np.full((2,3),i//2),{"prompt_sha256":str(i),"q2_pose_context":{
                              side:{"tcp_world_xyz_mm":[i,0,0],"tcp_to_live_grasp_marker_mm":10+i}
                              for side in ("left","right")}}))
    groups,tests=plan(cases)
    require(len(tests)==6 and groups[0]["status"]=="eligible_for_offline_measurement","Toy positive witness")
    for case,mean,dose,training in tests:
        keys=training["excluded_numeric_seed_families"]
        for pair in training["reference_pairs"]:
            require(all(int(k.split("/")[-1]) not in keys for k in pair.split("__")),"Held training leak")
    require(not plan(cases[:2])[1],"Single natural pair triggered a replay")
    changed=list(cases)
    changed[0]=Case(**{**vars(changed[0]),"observation":({"observation.state":np.r_[np.zeros(6),.00195,np.zeros(7)]},None,None)})
    require(not any(t[0].key==changed[0].key for t in plan(changed)[1]),"Unequal model-state commands mixed")
    rng=np.random.default_rng(301)
    raw=bf16_values(rng.normal(size=(64,2048)).astype(np.float32))
    v=rng.normal(size=2048);new,col=calibrate(raw,v,.5,1)
    require(new.shape==raw.shape and .4975<=col["effective_per_token_rms_l2"]<=.5025
            and col["effective_pooled_signed_cosine"]>.99,"BF16 calibration")
    require(abs(cosine(v,orthogonal(v)))<1e-12 and np.isclose(np.linalg.norm(v),np.linalg.norm(orthogonal(v))),
            "Action-independent orthogonal control changed direction length")
    baseline=np.zeros((50,14),np.float32); baseline[:,6]=-.006
    alt=baseline.copy();alt[:,6]=-.002;alt[:,7]=.01
    class DummyArm:
        tcp_offset=np.eye(4)
        def forward(self,q):
            t=np.eye(4);t[0,3]=q[0];return t,None,None
    _,m=motion(alt,baseline,{s:DummyArm() for s in ("left","right")})
    out=summarize_motion(50,m,alt,baseline)
    require(out["left"]["raw_grip_max_abs_delta"]>.003 and out["left"]["clipped_command_max_abs_delta"]==0
            and out["right"]["tcp_max_displacement_mm"]>9.9,"Output-floor or moving-arm control")
    synthetic_hook_test(raw,v,{"left":DummyArm(),"right":DummyArm()})
    print("Synthetic scene grouping, native-view hook, signed BF16 doses, controls and FK passed. Real policy replays: 0")


def synthetic_hook_test(raw,direction,arms):
    import tempfile
    from types import SimpleNamespace
    from unittest.mock import patch

    class FakeTensor:
        dtype="torch.bfloat16"
        device="cpu"
        def __init__(self,array): self.array=np.asarray(array)
        @property
        def shape(self): return self.array.shape
        def detach(self): return self
        def float(self): return self
        def cpu(self): return self
        def numpy(self): return self.array
        def tolist(self): return self.array.tolist()
        def prod(self,axis): return self.array.prod(axis)
        def clone(self): return FakeTensor(self.array.copy())
        def __getitem__(self,index): return FakeTensor(self.array[index])
        def __setitem__(self,index,value): self.array[index]=value.array

    class FakeVisual:
        spatial_merge_size=2
        hook=None
        def register_forward_hook(self,callback,with_kwargs):
            require(with_kwargs and self.hook is None,"Duplicate or malformed fake hook")
            self.hook=callback
            return SimpleNamespace(remove=lambda:setattr(self,"hook",None))

    visual=FakeVisual()
    model=SimpleNamespace(qwenvl_with_expert=SimpleNamespace(qwenvl=SimpleNamespace(visual=visual)))
    server=SimpleNamespace(vla=SimpleNamespace(model=model))
    torch=SimpleNamespace(as_tensor=lambda value,device,dtype:FakeTensor(value))
    tokens=np.stack((raw,raw,raw))
    zero=np.zeros((50,14),dtype=np.float32)
    obs=({"observation.state":np.zeros(14)},zero,17)
    changed_views=[]
    def fake_replay(s,rec,inputs,layers,torch_,np_,device,capture_features):
        require(s is server and inputs is obs and inputs[2]==17 and not capture_features,"Fixed fake inputs changed")
        current=FakeTensor(tokens.reshape(192,2048))
        if visual.hook is not None:
            current=visual.hook(visual,(),{"grid_thw":FakeTensor([[1,16,16]]*3)},current)
        delta=current.array.reshape(tokens.shape)-tokens
        changed_views.append([n for n in range(3) if np.any(delta[n])])
        result=zero.copy()
        result[:,6]=np.sum(delta[1].mean(0)*direction)/np.linalg.norm(direction)
        result[:,7]=delta[2].mean(0)[0]
        return result,{}
    with tempfile.TemporaryDirectory(prefix="synthetic-wrist-hook-") as tmp:
        root=Path(tmp);file=root/"fixture.npz";np.savez(file,tokens=tokens)
        case=Case(("synthetic",1),"test","empty_failure",object(),obs,{},file,np.zeros((3,2048)),
                  ("A","B"),np.zeros((2,3)),{"original_executed_commands":1})
        mean=np.stack((direction,direction,direction))
        with patch.object(replay,"replay_once",fake_replay):
            measured=measure(case,mean,.5,{},root,arms,server,torch,"cpu")
        require(measured["no_op_full_actions_byte_exact"] and measured["status"]=="measured_fixed_input_only"
                and changed_views==[[],[],[1],[1],[2],[2],[1],[1]] and visual.hook is None,
                "Native, sham, signed or orthogonal fake branch affected the wrong camera")
        with np.load(root/measured["output_archive"],allow_pickle=False) as packet:
            require(packet["right_minus"].shape==(50,14) and packet["left_orthogonal_plus"].shape==(50,14)
                    and packet["left_plus"][0,6]>0 and packet["left_minus"][0,6]<0,
                    "Synthetic branch labels, polarity or full-command archives differ")


if __name__=="__main__":
    main()
