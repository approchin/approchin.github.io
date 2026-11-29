#!/usr/bin/env python3
"""Paired original / -4 mm / +4 mm precontact simulation diagnostic.

freeze validates original receipts and materializes a single immutable window
of left joint targets. run independently resets each arm and sends exactly 50
recorded or window-modified Q0 commands through official RoboTwin take_action.
There is no policy connection, inference, online action correction, or score.
Source arguments refer to unpacked run roots, each containing pick_dual_bottles/.
Root defaults match the existing runtime; --urdf and source overrides allow a
fully local input/kinematics check. 'self-test' requires only NumPy and a URDF.
"""

import argparse
from collections import defaultdict
from contextlib import contextmanager
import gzip
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np

import audit_capture
import hammer_kinematics as fk
import replay_observed_bottle_trace as native
import run_baseline as baseline
import summarize as atlas
from measure_alarmclock import arms_from_urdf
from precheck_scene import input_digests
from screen_bottle_development import EVIDENCE_FILES, load_frames
from telemetry import Telemetry


TASK = "pick_dual_bottles"
PLAN = "wsp-offline-q0-bottle-geometry-plan-v1"
BRANCHES = ("original", "minus", "plus")
MARKER = "bottle_precontact_geometry.pid"
SIGNS = {"original":0, "minus":-1, "plus":1}
VIEW_KEYS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
AXES = (("left","bottle1"),("right","bottle2"))
MM = .004
COMMAND_LIMITS = {"absolute_axis_error_mm":.25, "transverse_mm":.25, "orientation_error_deg":.25}
# Archive quantities are recorded to seven decimals. All tolerances are fixed
# before simulation. RGB/state and native policy command identities are exact.
LIMITS = {"pose_position_m":1e-5, "pose_angle_rad":1e-4, "joint_coordinates":1e-5,
          "gripper_command":1e-6, "finger_contact_position_m":2e-5}


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def file_sha(path):
    return baseline.paired.hash_file(path)


def array_sha(a):
    return sha(np.ascontiguousarray(a,dtype="<f4").tobytes())


def read(path):
    return atlas.read_object(path)


def write_new(path, data):
    from split_manifest import write_exclusive
    write_exclusive(path,data)


def paths(args):
    runtime = args.runtime_root.resolve()
    atlas_dir = runtime/"failure_atlas"
    return {
        "runtime":runtime, "observed":(args.observed_root or atlas_dir/"runs").resolve(),
        "capture":(args.observed_capture or atlas_dir/"bottle_observed_seed_replays").resolve(),
        "observed_audit":(args.observed_audit or atlas_dir/"bottle_observed_seed_visual_tokens/native_input_audit.json").resolve(),
        "development":(args.development_root or atlas_dir/"bottle_development_run34").resolve(),
        "urdf":(args.urdf or runtime/"RoboTwin/assets/embodiments/aloha-agilex/urdf/arx5_description_isaac.urdf").resolve(),
        "ledger":args.physics_ledger.resolve() if args.physics_ledger else None,
    }


def scene_file(root, seed):
    matches=list((root/TASK/TASK/"rollouts").glob(f"*_seed{seed}_*/episode.json"))
    require(len(matches)==1, "expected one original fixed-bottle scene")
    return matches[0]


class Inputs:
    def __init__(self, dirs, seeds):
        require(seeds and len(seeds)==len(set(seeds)), "distinct observed/development seeds required")
        self.dirs = dirs
        self.audit = {}
        self.protocol = {}
        self.ledger = None
        if dirs["ledger"]:
            doc = read(dirs["ledger"])
            require(doc.get("schema")=="wsp-fixed-bottle-first-left-close-v1", "unexpected physics ledger")
            self.ledger = {r["seed"]:r["source_sha256"] for r in doc["scenes"]}
        blocks={seed//100000-1 for seed in seeds}
        require(blocks<={31,34}, "only observed block 31 and Development block 34 are in this diagnostic")
        tasks=set(atlas.official_tasks(atlas.DEFAULT_CATALOG))
        for block in blocks:
            root=dirs["observed"] if block==31 else dirs["development"]
            run=root/TASK
            protocol,_,_=atlas.run_protocol(run,tasks,development_seed=None if block==31 else 34)
            require(protocol["tasks"]==[TASK] and atlas.receipt_status(run,protocol)=="matched", "original server identity missing")
            self.protocol[block]=protocol
            if block==31:
                path=dirs["observed_audit"]
                doc=read(path)
                require(doc["schema"]=="lingbot-randomized-capture-audit-v1" and doc["base_sha256"]==atlas.CHECKPOINT_SHA
                        and doc["saved_queries"]==doc["exact_queries"]>0, "expected exact original capture audit")
            else:
                path=root/"native_input_audit.json"
                doc,verified=audit_capture.audit_development(root,[TASK],34)
                require(doc==read(path) and len(verified)==doc["verified_queries"]>0
                        and protocol.get("specialty_diagnostic")=="fixed_dual_bottles_q2_empty_vs_hold_development",
                        "Development capture audit mismatch")
            self.audit[block]=(file_sha(path),doc)

    def get(self, seed):
        block=seed//100000-1
        root=self.dirs["observed"] if block==31 else self.dirs["development"]
        path=scene_file(root,seed)
        raw={name:(path.parent/name).read_bytes() for name in EVIDENCE_FILES}
        hashes={k:sha(v) for k,v in raw.items()}
        if self.ledger is not None:
            require(hashes==self.ledger.get(seed), "original four-artifact physics ledger mismatch")
        ep,initial,states,actions,queries=load_frames(raw)
        require(ep["task"]==TASK and ep["actual_seed"]==seed and ep["run_seed"]==block and
                ep["scene_parameters"]=={"{A}":"001_bottle/base13","{B}":"001_bottle/base16"} and
                len(states)>50 and queries[0]["timestep"]==0 and queries[1]["timestep"]==50,
                "Q0 and the original Q1 boundary are required")
        meta=json.loads(raw["atlas.json"])
        require(meta["telemetry"]["summary"]["complete_action_samples"]==len(states), "incomplete original telemetry")
        audit_sha,doc=self.audit[block]
        rows=[r for r in doc["episodes"] if r["actual_seed"]==seed and r["task"]==TASK]
        require(len(rows)==1 and rows[0]["official_success"]==ep["official_success"],"missing native audit scene")
        ar=rows[0]
        require(ar.get("episode_metadata_matched") is True if block==31 else ar["episode_sha256"]==hashes["episode.json"],
                "native audit source episode differs")
        q0=[q for q in ar["queries"] if q["chunk_index"]==0]
        require(len(q0)==1,"Q0 missing from original recorded inputs")
        q0=q0[0]
        if block==31:
            require(all(q0.get(k) is True for k in ("input_and_noise_matched","executed_commands_matched","exact")),
                    "unverified native input or output")
        captured=scene_file(self.dirs["capture"] if block==31 else root,seed)
        snap=captured.parent/"observations/chunk_000.npz"
        require(file_sha(snap)==q0["snapshot_sha256"] and q0["timestep"]==0 and q0["executed_commands"]==50
                and q0["input_sha256"]==queries[0]["input_sha256"] and q0["noise_sha256"]==queries[0]["noise"]["sha256"],
                "native Q0 packet, images, or noise audit mismatch")
        for q in queries[:2]:
            req=q["noise"]
            require(req["seed"]==baseline.paired.derived_seed("flow",TASK,seed,q["chunk_index"]) and
                    req["shape"]==[1,50,75] and req["dtype"]=="torch.bfloat16" and atlas.is_sha256(req["sha256"]),
                    "invalid original noise receipt")
        _,commands,_=audit_capture.replay.load_observation(audit_capture.replay.Recording(snap,ep,queries[0]),np)
        require(commands.dtype==np.float32 and commands.shape==(50,14)
                and audit_capture.matches_commands([r["action"] for r in actions[:50]],commands), "Q0 action bytes differ")
        source={"cohort":"observed_run31" if block==31 else "development_run34", "actual_seed":seed,
            "episode_index":ep["episode_index"],"assets":ep["scene_parameters"],"original_official_success":ep["official_success"],
            "initial_head_hash":ep["initial_head_rgb_sha256"],
            "native_audit_sha256":audit_sha,"original_sha256":hashes,"original_model_sha256":atlas.CHECKPOINT_SHA,
            "source_run_sha256":file_sha(root/TASK/"run.json"),"source_server_sha256":file_sha(root/TASK/"server-source.json"),
            "setup_python_seed":baseline.paired.derived_seed("scene-python",TASK,seed),
            "q0_packet_sha256":q0["snapshot_sha256"],"native_command_sha256":array_sha(commands),
            "queries":[{k:q[k] for k in ("chunk_index","timestep","input_sha256","noise")} for q in queries[:2]]}
        return SimpleNamespace(seed=seed,episode=ep,initial=initial,states=states[:50],actions=actions[:50],
                               source=source,commands=commands,protocol=self.protocol[block])


def left_limits(path):
    joints={j.get("name"):j for j in ET.fromstring(path.read_bytes()).findall("joint")}
    return np.array([[float(joints[f"fl_joint{k}"].find("limit").get(field)) for field in ("lower","upper")]
                     for k in range(1,7)])


def envelope(n):
    require(4<=n<=8, "choose a window containing 4 to 8 action indices")
    a=np.sin(np.pi*np.arange(1,n+1)/(n+1))**2
    return a/max(a)


def orientation_residual(target, actual):
    r=target@actual.T
    return .5*np.array([r[2,1]-r[1,2],r[0,2]-r[2,0],r[1,0]-r[0,1]])


def shift_tcp(arm, limits, q, metres):
    q=np.asarray(q,dtype=np.float64)
    native_pose=arm.forward(q)[0]@arm.tcp_offset
    goal=native_pose.copy()
    goal[:3,3]+=native_pose[:3,1]*metres
    trial=q.copy()
    for _ in range(6):
        link,origins,axes=arm.forward(trial)
        now=link@arm.tcp_offset
        jpos=np.cross(axes,now[:3,3]-origins).T
        jac=np.vstack([jpos,.1*axes.T])
        rhs=np.r_[goal[:3,3]-now[:3,3],.1*orientation_residual(goal[:3,:3],now[:3,:3])]
        # Fixed geometric inverse with no behavioral parameter search.
        trial+=np.linalg.solve(jac.T@jac+1e-6*np.eye(6),jac.T@rhs)
    result=trial.astype("<f4")
    require(np.isfinite(result).all() and np.all((result>=limits[:,0])&(result<=limits[:,1])),
            "requested geometric command falls outside pinned left joint limits")
    # Use double-precision trigonometry to verify the already quantized wire
    # command. Float32 sin/cos can make trace/acos report spurious rotations.
    pose=arm.forward(result.astype(np.float64))[0]@arm.tcp_offset
    xyz=native_pose[:3,:3].T@(pose[:3,3]-native_pose[:3,3])
    rot=fk.rotation_error(pose[:3,:3],native_pose[:3,:3])
    require(abs(xyz[1]-metres)*1000<=COMMAND_LIMITS["absolute_axis_error_mm"]
            and np.linalg.norm(xyz[[0,2]])*1000<=COMMAND_LIMITS["transverse_mm"]
            and np.rad2deg(rot)<=COMMAND_LIMITS["orientation_error_deg"],"geometric inverse did not meet registered pose fidelity")
    return result,xyz,rot


def materialize(commands, arm, limits, start, count):
    require(0<=start<=50-count and commands.shape==(50,14) and commands.dtype==np.float32,"invalid Q0 window or actions")
    weights=envelope(count)
    bundles={}
    for branch in BRANCHES:
        arr=commands.copy()
        for i,w in enumerate(weights):
            if SIGNS[branch]:
                arr[start+i,:6],_,_=shift_tcp(arm,limits,commands[start+i,:6],SIGNS[branch]*MM*w)
        bundles[branch]=arr
    return bundles


def verify_commands(commands, source_actions, branch, arm, limits, start, count):
    require(commands.dtype==np.float32 and source_actions.dtype==np.float32 and commands.shape==source_actions.shape==(50,14),
            "unexpected command matrix")
    require(commands[:,6:].tobytes()==source_actions[:,6:].tobytes() and
            commands[:start].tobytes()==source_actions[:start].tobytes() and
            commands[start+count:].tobytes()==source_actions[start+count:].tobytes(),"outside-window, gripper or right-arm change")
    if branch=="original":
        require(commands.tobytes()==source_actions.tobytes(),"original branch changed")
    checked=[]
    for i,w in enumerate(envelope(count)):
        t=start+i
        old=arm.forward(source_actions[t,:6].astype(np.float64))[0]@arm.tcp_offset
        new=arm.forward(commands[t,:6].astype(np.float64))[0]@arm.tcp_offset
        displacement=old[:3,:3].T@(new[:3,3]-old[:3,3])
        rotation=fk.rotation_error(new[:3,:3],old[:3,:3])
        axis_error=abs(displacement[1]-SIGNS[branch]*MM*w)*1000
        transverse=np.linalg.norm(displacement[[0,2]])*1000
        require(axis_error<=COMMAND_LIMITS["absolute_axis_error_mm"] and transverse<=COMMAND_LIMITS["transverse_mm"]
                and np.rad2deg(rotation)<=COMMAND_LIMITS["orientation_error_deg"],
                "frozen action failed the local-TCP geometry test")
        if branch!="original":
            require(np.all((commands[t,:6]>=limits[:,0])&(commands[t,:6]<=limits[:,1])),"frozen command exceeds limits")
        checked.append({"action":t,"local_xyz_mm":(displacement*1000).tolist(),"absolute_axis_error_mm":float(axis_error),
                        "transverse_mm":float(transverse),"rotation_error_rad":rotation})
    return checked


def freeze(args):
    dirs=paths(args)
    require(0<=args.repeat_original_first<=len(args.seeds), "invalid count of repeated original controls")
    inputs=Inputs(dirs,args.seeds)
    arm=arms_from_urdf(dirs["urdf"])["left"]
    limits=left_limits(dirs["urdf"])
    plan={"schema":PLAN,"task":TASK,"window_start":args.window_start,"window_count":args.window_count,
          "envelope":"sin^2(pi*(j+1)/(count+1)), normalized by its window maximum; zero outside",
          "frame":"native left TCP local +Y, original orientation fixed separately at each raw action",
          "peak_mm":MM*1000,"branch_order":list(BRANCHES),"reproduction_limits":LIMITS,"static_command_limits":COMMAND_LIMITS,
          "repeat_original_first":args.repeat_original_first,"primary_metric":"norm(left grasp marker at action 49 minus action 39) in mm",
          "evaluator_source_sha256":file_sha(Path(__file__)),"telemetry_source_sha256":file_sha(Path(sys.modules[Telemetry.__module__].__file__)),
          "urdf_sha256":file_sha(dirs["urdf"]),"physics_ledger_sha256":file_sha(dirs["ledger"]) if dirs["ledger"] else None,
          "scenes":[],"official_scores_created":0}
    for seed in args.seeds:
        case=inputs.get(seed)
        bundles=materialize(case.commands,arm,limits,args.window_start,args.window_count)
        specs={}
        for branch,arr in bundles.items():
            checked=verify_commands(arr,case.commands,branch,arm,limits,args.window_start,args.window_count)
            specs[branch]={"command_sha256":array_sha(arr), "geometry":checked,
                          "window_left6_f32le_hex":np.ascontiguousarray(arr[args.window_start:args.window_start+args.window_count,:6],dtype="<f4").tobytes().hex()}
        plan["scenes"].append({"source":case.source,"branches":specs})
    write_new(args.plan,plan)
    print(json.dumps({"status":"frozen","scenes":len(args.seeds),"plan_sha256":file_sha(args.plan),"simulation_runs":0}))


def decode(spec,case,branch,start,count,arm,limits):
    require(case.source==spec["source"],"current artifacts differ from the frozen scene")
    record=spec["branches"][branch]
    arr=case.commands.copy()
    vals=np.frombuffer(bytes.fromhex(record["window_left6_f32le_hex"]),dtype="<f4")
    require(vals.size==count*6 and np.isfinite(vals).all(),"invalid frozen binary values")
    arr[start:start+count,:6]=vals.reshape(count,6)
    require(array_sha(arr)==record["command_sha256"],"frozen command digest mismatch")
    verify_commands(arr,case.commands,branch,arm,limits,start,count)
    return arr


def contact_map(state):
    pairs=defaultdict(lambda:[0,[]])
    for row in state["contacts"]:
        a,b=row[:2]
        if not any(v.startswith(("object/bottle1","object/bottle2","gripper/")) for v in (a,b)):
            continue
        key=tuple(sorted((a,b)))
        pairs[key][0]+=int(row[2])
        if len(row)==4:
            pairs[key][1].extend(row[3])
    return pairs


def physical_difference(a,b):
    result={"pose_position_m":0.,"pose_angle_rad":0.,"joint_coordinates":0.,"gripper_command":0.,
            "finger_contact_position_m":0.,"contact_topology_equal":True,"exact_recorded_fields":True}
    require(not a.get("missing") and not b.get("missing"),"missing passive physics channel")
    for side,actor in AXES:
        for x,y in ((a["tcp_world"][side],b["tcp_world"][side]),
                    (a["objects"][actor]["pose"],b["objects"][actor]["pose"])):
            x,y=fk.measured_pose(x),fk.measured_pose(y)
            result["pose_position_m"]=max(result["pose_position_m"],float(np.linalg.norm(x[:3,3]-y[:3,3])))
            result["pose_angle_rad"]=max(result["pose_angle_rad"],fk.rotation_error(x[:3,:3],y[:3,:3]))
        left,right=a["grippers"][side],b["grippers"][side]
        result["joint_coordinates"]=max(result["joint_coordinates"],float(np.max(np.abs(np.subtract(left["finger_qpos"],right["finger_qpos"])))))
        result["gripper_command"]=max(result["gripper_command"],abs(left["command"]-right["command"]))
    first,second=contact_map(a),contact_map(b)
    result["contact_topology_equal"]=first.keys()==second.keys()
    result["exact_recorded_fields"]=all(a[k]==b[k] for k in ("tcp_world","objects","grippers")) and first.keys()==second.keys()
    for key in first.keys() & second.keys():
        na,x=first[key]
        nb,y=second[key]
        if na!=nb or len(x)!=len(y):
            result["contact_topology_equal"]=False
            result["exact_recorded_fields"]=False
        elif x:
            result["exact_recorded_fields"] &= sorted(map(tuple,x))==sorted(map(tuple,y))
            dist=np.linalg.norm(np.asarray(x)[:,None,:]-np.asarray(y)[None,:,:],axis=2)
            result["finger_contact_position_m"]=max(result["finger_contact_position_m"],
                                                     float(max(dist.min(axis=0).max(),dist.min(axis=1).max())))
    return result


class StepMeter:
    """Count executed line visits to scene.step() in the pinned official controller."""
    def __init__(self, fn):
        self.code=None
        self.line=None
        self.source_line=None
        self.count=None
        try:
            code=fn.__func__.__code__
            lines,start=inspect.getsourcelines(fn)
            hits=[i for i,text in enumerate(lines) if text.strip()=="self.scene.step()"]
            if len(hits)==1 and sys.gettrace() is None:
                self.code,self.line=code,start+hits[0]
                self.source_line=self.line
        except (AttributeError,OSError,TypeError):
            pass

    @contextmanager
    def measure(self):
        self.count=None if self.code is None else 0
        if self.code is None:
            yield
            return
        def local(frame,event,arg):
            if event=="line" and frame.f_lineno==self.line:
                self.count+=1
            return local
        def dispatch(frame,event,arg):
            return local if frame.f_code is self.code else None
        old=sys.gettrace()
        try:
            sys.settrace(dispatch)
            yield
        finally:
            sys.settrace(old)


def marker(state, initial, name, key):
    config=initial["actors"][name]["local_reference_data"]
    annotations=np.asarray(config[key])
    xyz=annotations[0,:3,3]*config["scale"]
    if key=="contact_points_pose":
        require(np.allclose(annotations[:,:3,3]*config["scale"],xyz,atol=1e-8,rtol=0),"bottle annotations do not share a grasp point")
    return (fk.measured_pose(state["objects"][name]["pose"])@np.r_[xyz,1])[:3]


def measures(state, initial):
    output={}
    for side,name in AXES:
        grip=state["grippers"][side]
        grasp=marker(state,initial,name,"contact_points_pose")
        fun=marker(state,initial,name,"functional_matrix")
        reset=marker(initial["state"],initial,name,"contact_points_pose")
        reset_pose=fk.measured_pose(initial["state"]["objects"][name]["pose"])
        pose=fk.measured_pose(state["objects"][name]["pose"])
        touching={v for row in state["contacts"] if initial["actors"][name]["body"] in row[:2] and row[2]>0
                  for v in row[:2] if v in initial["grippers"][side]["driven_contact_bodies"]}
        output[side]={"grasp_marker_world_m":grasp.tolist(),"functional0_world_m":fun.tolist(),
                      "grasp_marker_displacement_from_reset_mm":((grasp-reset)*1000).tolist(),
                      "long_axis_change_from_reset_deg":float(np.rad2deg(np.arccos(np.clip(reset_pose[:3,1]@pose[:3,1],-1,1)))),
                      "tcp_minus_grasp_marker_world_mm":((np.asarray(state["tcp_world"][side][:3])-grasp)*1000).tolist(),
                      "touching_assigned_fingers":sorted(touching),"applied_command":grip["command"],
                      "physical_finger_qpos_mm":(np.asarray(grip["finger_qpos"])*1000).tolist()}
    return output


def arm_positions(env, real):
    name="get_{}_arm_real_jointState" if real else "get_{}_arm_jointState"
    return [float(v) for side,_ in AXES for v in getattr(env.robot,name.format(side))()]


def assert_reproduced(difference):
    require(difference["exact_recorded_fields"] and difference.get("exact_drive_and_actual_f32",True)
            and difference["contact_topology_equal"] and all(difference[k]<=v for k,v in LIMITS.items()),
            "native trajectory or identical prefix did not reproduce its source physics (see last recorded action)")


def paired_effect(current, off, original_left_rotation):
    result={}
    for side,name in AXES:
        cur=fk.measured_pose(current["state"]["tcp_world"][side])
        base=fk.measured_pose(off["state"]["tcp_world"][side])
        delta=cur[:3,3]-base[:3,3]
        p=current["measures"][side]
        b=off["measures"][side]
        obj=fk.measured_pose(current["state"]["objects"][name]["pose"])
        old=fk.measured_pose(off["state"]["objects"][name]["pose"])
        result[side]={
            "measured_tcp_delta_world_mm":(delta*1000).tolist(),
            "measured_tcp_distance_mm":float(np.linalg.norm(delta)*1000),
            "measured_tcp_orientation_change_rad":fk.rotation_error(cur[:3,:3],base[:3,:3]),
            "bottle_root_displacement_mm":float(np.linalg.norm(obj[:3,3]-old[:3,3])*1000),
            "bottle_orientation_change_rad":fk.rotation_error(obj[:3,:3],old[:3,:3]),
            "grasp_marker_delta_world_mm":(np.subtract(p["grasp_marker_world_m"],b["grasp_marker_world_m"])*1000).tolist(),
            "functional0_delta_world_mm":(np.subtract(p["functional0_world_m"],b["functional0_world_m"])*1000).tolist(),
            "finger_qpos_delta_mm":np.subtract(p["physical_finger_qpos_mm"],b["physical_finger_qpos_mm"]).tolist(),
            "assigned_finger_contacts_match":p["touching_assigned_fingers"]==b["touching_assigned_fingers"]}
        if side=="left":
            result[side]["measured_tcp_delta_in_native_command_axes_mm"]=(original_left_rotation.T@delta*1000).tolist()
    return result


def outcome(history):
    summary={}
    for side,_ in AXES:
        before=history[39]["measures"][side]
        final=history[49]["measures"][side]
        d=np.subtract(final["grasp_marker_world_m"],before["grasp_marker_world_m"])*1000
        summary[side]={"marker_delta_world_39_to_49_mm":d.tolist(),"D49_mm":float(np.linalg.norm(d)),
            "bottle_axis_change_from_reset_at_49_deg":final["long_axis_change_from_reset_deg"],
            "first_assigned_finger_contact":next((r["action_index"] for r in history if r["measures"][side]["touching_assigned_fingers"]),None),
            "first_assigned_bilateral_contact":next((r["action_index"] for r in history
                                                    if len(r["measures"][side]["touching_assigned_fingers"])==2),None),
            "first_20mm_marker_shift_from_reset":next((r["action_index"] for r in history
                if np.linalg.norm(r["measures"][side]["grasp_marker_displacement_from_reset_mm"])>=20),None)}
    return summary


def branch_run(case, branch, commands, start, factory, config, folder, native_left_fk, original_states=None,
               packet_fn=native.native_packet, telemetry_cls=Telemetry, digest_inputs=input_digests):
    env=factory()
    ready=False
    result={"branch":branch,"completed":False,"new_official_scores":0,"model_calls":0,"actions":0,
            "source_command_sha256":case.source["native_command_sha256"],"issued_command_sha256":array_sha(commands)}
    history=[]
    output_path=folder/f"{branch}.physics.jsonl.gz"
    try:
        random.seed(case.source["setup_python_seed"])
        env.setup_demo(now_ep_num=case.episode["episode_index"],seed=case.seed,is_test=True,**config)
        ready=True
        env.set_instruction(instruction=case.episode["instruction"])
        telemetry=telemetry_cls(env)
        initial=telemetry.initial()
        require(not initial.get("missing") and all(initial.get(k)==case.initial.get(k) for k in
            ("actors","grippers","initial_articulation_joints","scene_randomization","scene_rigid_entities")),
            "reset scene body, articulation, randomization or annotation identity changed")
        meter=StepMeter(env.take_action)
        get_dt=getattr(getattr(env,"scene",None),"get_timestep",None)
        dt=float(get_dt()) if callable(get_dt) else None
        require(dt is None or np.isfinite(dt) and dt>0,"invalid physics timestep")
        result["physics_dt_seconds"]=dt
        result["substep_counter_source_line"]=meter.source_line
        result["substep_counter_method"]="official scene.step() line visits" if meter.code else "unavailable"
        with gzip.open(output_path,"xt",encoding="utf-8",compresslevel=3) as log:
            def emit(row):
                log.write(json.dumps(row,ensure_ascii=False,allow_nan=False,separators=(",",":"))+"\n")
            packet=packet_fn(env,case.episode,0)
            q0hash=digest_inputs(packet)
            init_difference=physical_difference(initial["state"],case.initial["state"])
            emit({"event":"initial","source_comparison":init_difference,"q0_input_sha256":q0hash,"state":initial})
            require(q0hash==case.source["queries"][0]["input_sha256"] and packet["wsp_noise_seed"]==case.source["queries"][0]["noise"]["seed"]
                    and packet["task"]==case.episode["instruction"],"Q0 observation, prompt or noise identity differs")
            assert_reproduced(init_difference)
            for t,action in enumerate(commands):
                require(env.take_action_cnt==t and not env.eval_success,"unexpected early termination in frozen Q0")
                with meter.measure():
                    env.take_action(action.copy())
                require(env.take_action_cnt==t+1,"official controller skipped an action")
                state=telemetry.observe()
                require(state["action_index"]==t and not state.get("missing"),"incomplete passive measurement")
                actual=arm_positions(env,True)
                drive=arm_positions(env,False)
                joint_diff=max(float(np.max(np.abs(np.subtract(actual,case.actions[t]["actual_joint_state_after"])))),
                               float(np.max(np.abs(np.subtract(drive,case.actions[t]["state_after"])))))
                original_delta=physical_difference(state,case.states[t])
                original_delta["joint_coordinates"]=max(original_delta["joint_coordinates"],joint_diff)
                original_delta["exact_drive_and_actual_f32"]=(array_sha(actual)==array_sha(case.actions[t]["actual_joint_state_after"])
                                                              and array_sha(drive)==array_sha(case.actions[t]["state_after"]))
                pair_delta=None
                if original_states is not None:
                    other=original_states[t]
                    pair_delta=physical_difference(state,other["state"])
                    pair_delta["joint_coordinates"]=max(pair_delta["joint_coordinates"],
                        float(np.max(np.abs(np.subtract(actual,other["actual"])))),
                        float(np.max(np.abs(np.subtract(drive,other["drive"])))))
                    pair_delta["exact_drive_and_actual_f32"]=array_sha(actual)==array_sha(other["actual"]) and array_sha(drive)==array_sha(other["drive"])
                row={"event":"executed_action","action_index":t,"command":action.tolist(),"drive":drive,"actual":actual,
                     "scene_steps":meter.count,"state":state,"measures":measures(state,initial),
                     "original_archive_difference":original_delta,"matched_zero_difference":pair_delta}
                if original_states is not None:
                    row["measured_effect_vs_zero"]=paired_effect(row,original_states[t],native_left_fk[t,:3,:3])
                emit(row)
                result["actions"]=t+1
                history.append(row)
                if branch in {"original","original_repeat"} or t<start:
                    assert_reproduced(original_delta)
                    if pair_delta is not None:
                        assert_reproduced(pair_delta)
                        require(row["scene_steps"]==original_states[t]["scene_steps"],"identical commands changed substep count")
            packet=packet_fn(env,case.episode,1)
            q1hash=digest_inputs(packet)
            result["q1_input_matches_original"]=q1hash==case.source["queries"][1]["input_sha256"]
            emit({"event":"q1_boundary_no_query_issued","completed_q0_actions":50,"input_sha256":q1hash,
                  "input_matches_original":result["q1_input_matches_original"]})
            if branch in {"original","original_repeat"}:
                require(result["q1_input_matches_original"],"unperturbed Q1 observation differs from the original")
        result["completed"]=True
        result["physics_sha256"]=file_sha(output_path)
        result["total_scene_steps"]=sum(r["scene_steps"] for r in history) if meter.code else None
        result["outcome"]=outcome(history)
        if original_states is not None:
            native_outcome=outcome(original_states)
            result["D49_difference_vs_zero_mm"]={side:result["outcome"][side]["D49_mm"]-native_outcome[side]["D49_mm"] for side,_ in AXES}
        return history
    except BaseException as error:
        result["error"]=f"{type(error).__name__}: {error}"
        raise
    finally:
        try:
            if ready:
                env.close_env(clear_cache=True)
        except Exception as error:
            result.update(completed=False,cleanup_error=f"{type(error).__name__}: {error}")
            raise
        finally:
            write_new(folder/f"{branch}.receipt.json",result)


@contextmanager
def simulation_lane(dirs, ref, deadline):
    root=dirs["runtime"]/"failure_atlas"
    controller=root/"bottle_precontact_geometry_controller"
    controller.mkdir(exist_ok=True)
    marker=root/MARKER
    with ref.run_lock(controller):
        if marker.exists():
            pid=int(marker.read_text().strip())
            process=Path("/proc")/str(pid)
            try:
                live=process.joinpath("stat").read_text().rsplit(")",1)[1].split()[0]!="Z"
                argv=process.joinpath("cmdline").read_bytes().split(b"\0")
            except FileNotFoundError:
                live,argv=False,[]
            require(not (live and any(Path(os.fsdecode(v)).name==Path(__file__).name for v in argv if v)),
                    "another precontact replay owns its lane")
            marker.unlink()
        try:
            native.reserve_lane(dirs["runtime"],deadline,MARKER)
            yield
        finally:
            if marker.exists() and marker.read_text().strip()==str(os.getpid()):
                marker.unlink()


def run(args):
    dirs=paths(args)
    require(file_sha(args.plan)==args.plan_sha256,"plan does not match the supplied immutable hash")
    plan=read(args.plan)
    require(plan["schema"]==PLAN and plan["task"]==TASK and plan["peak_mm"]==4 and plan["branch_order"]==list(BRANCHES)
            and plan["evaluator_source_sha256"]==file_sha(Path(__file__)) and plan["urdf_sha256"]==fk.URDF_SHA256
            and plan["telemetry_source_sha256"]==file_sha(Path(sys.modules[Telemetry.__module__].__file__))
            and plan["reproduction_limits"]==LIMITS and plan["static_command_limits"]==COMMAND_LIMITS,
            "plan implementations or physical limits differ")
    require((file_sha(dirs["ledger"]) if dirs["ledger"] else None)==plan["physics_ledger_sha256"],"different external physics ledger")
    start,count=plan["window_start"],plan["window_count"]
    repeat=plan["repeat_original_first"]
    require(4<=count<=8 and 0<=start<=50-count and type(repeat) is int and 0<=repeat<=len(plan["scenes"])
            and args.lane_timeout>0,"bad frozen parameters")
    cases=Inputs(dirs,[s["source"]["actual_seed"] for s in plan["scenes"]])
    arm=arms_from_urdf(dirs["urdf"])["left"]
    limits=left_limits(dirs["urdf"])
    output=args.output_dir.resolve()
    protected=(dirs["observed"],dirs["capture"],dirs["development"],dirs["runtime"]/"RoboTwin",dirs["runtime"]/"lingbot-vla")
    require(all(not output.is_relative_to(p) and not p.is_relative_to(output) for p in protected),"use a separate diagnostic output")
    sim_urdf=dirs["runtime"]/"RoboTwin/assets/embodiments/aloha-agilex/urdf/arx5_description_isaac.urdf"
    require(file_sha(sim_urdf)==plan["urdf_sha256"],"simulator embodiment differs from the frozen one")
    ref=baseline.paired.load_phase1(baseline.WSP/"phase1/phase1_eval.py")
    prepared=[]
    for spec in plan["scenes"]:
        case=cases.get(spec["source"]["actual_seed"])
        commands={b:decode(spec,case,b,start,count,arm,limits) for b in BRANCHES}
        cli=SimpleNamespace(lingbot_root=dirs["runtime"]/"lingbot-vla", robotwin_root=dirs["runtime"]/"RoboTwin",
            tasks=[TASK],setting="demo_randomized",instruction_type="unseen",seed=case.episode["run_seed"],
            episodes=baseline.TARGET_EPISODES,checkpoint_revision=ref.CHECKPOINT_REVISION,inference_timeout=180)
        require(all(case.protocol.get(k)==v for k,v in ref.run_protocol(cli).items()),"runtime/source commit differs")
        prepared.append((case,commands,cli))
    original_cwd=Path.cwd()
    output.mkdir(parents=True,exist_ok=False)
    counts={"schema":"wsp-bottle-q0-geometry-run-v1","plan_sha256":args.plan_sha256,
            "planned_scenes":len(prepared),"completed_scenes":0,"official_scores_created":0,"policy_calls":0,
            "window_start":start,"window_count":count,"direction_primary":"minus","scene_results":[]}
    try:
        with simulation_lane(dirs,ref,time.monotonic()+args.lane_timeout):
            # Runtime and assets are common dependencies. Build them once outside the
            # case loop. Each branch constructs and closes its own physical scene.
            cli=prepared[0][2]
            evaluator,_unused_client_type=ref.load_evaluator(cli)
            cfg,_=ref.task_config(evaluator,cli,TASK)
            cfg.update(eval_mode=True,eval_video_save_dir=None)
            factory=lambda:evaluator.class_decorator(TASK)
            for ordinal,(case,commands,_) in enumerate(prepared):
                folder=output/f"seed{case.seed}"
                folder.mkdir()
                statuses={}
                native_states=None
                native_fk=np.array([arm.forward(row[:6].astype(np.float64))[0]@arm.tcp_offset for row in case.commands])
                branches=(*BRANCHES,"original_repeat") if ordinal<repeat else BRANCHES
                for branch in branches:
                    if branch!="original" and native_states is None:
                        statuses[branch]="not_run_unverified_original"
                        write_new(folder/f"{branch}.receipt.json",{"branch":branch,"completed":False,
                                  "status":statuses[branch],"new_official_scores":0,"actions":0})
                        continue
                    try:
                        actual=commands["original" if branch=="original_repeat" else branch]
                        rows=branch_run(case,branch,actual,start,factory,cfg,folder,native_fk,native_states)
                        if branch=="original":
                            native_states=rows
                        statuses[branch]="complete"
                    except Exception as error:
                        statuses[branch]="failed"
                        # Also retain failures that preceded initialization of the environment.
                        receipt=folder/f"{branch}.receipt.json"
                        if not receipt.exists():
                            write_new(receipt,{"branch":branch,"completed":False,"actions":0,"new_official_scores":0,
                                              "error":f"{type(error).__name__}: {error}"})
                pair_complete=all(statuses[b]=="complete" for b in BRANCHES)
                counts["completed_scenes"]+=int(pair_complete)
                counts["scene_results"].append({"seed":case.seed,"branches":statuses,"primary_triplet_complete":pair_complete})
                print(f"Completed diagnostic case {ordinal+1}/{len(prepared)}: {statuses}",flush=True)
        counts["status"]="complete" if counts["completed_scenes"]==len(prepared) else "partial_primary_pairs"
    except BaseException as error:
        counts.update(status="incomplete",error=f"{type(error).__name__}: {error}")
        raise
    finally:
        os.chdir(original_cwd)
        write_new(output/"run-receipt.json",counts)
    print(json.dumps(counts))
    return 0 if counts["status"]=="complete" and all(
        r["branches"].get("original_repeat","complete")=="complete" for r in counts["scene_results"]) else 1


def self_test(urdf):
    """Synthetic CPU exercise of actuator slots, branch timing, passive tracing and failure gates."""
    import tempfile
    arms=arms_from_urdf(urdf)
    arm,limits=arms["left"],left_limits(urdf)
    n,start,count=50,40,7
    commands=np.zeros((n,14),dtype=np.float32)
    commands[:,:6]=np.array([.13,.7,1.2,.15,.21,-.1])
    commands[:,7:13]=np.array([-.2,.75,1.25,.22,-.15,.16])
    commands[:,0]+=np.arange(n)*.0002
    commands[:,7]-=np.arange(n)*.0001
    commands[:,[6,13]]=1.
    bundles=materialize(commands,arm,limits,start,count)
    for branch,arr in bundles.items():
        checks=verify_commands(arr,commands,branch,arm,limits,start,count)
        require(len(checks)==count and checks[3]["action"]==43,"fixture envelope")
    wrong=bundles["minus"].copy()
    wrong[start,13]=0.
    try:
        verify_commands(wrong,commands,"minus",arm,limits,start,count)
    except ValueError:
        pass
    else:
        raise AssertionError("right-hand command change passed")

    class Scene:
        def __init__(self):
            self.steps=0
        def step(self):
            self.steps+=1
        def get_timestep(self):
            return .004

    class Env:
        def setup_demo(self, **_):
            self.take_action_cnt=0
            self.eval_success=False
            self.scene=Scene()
            self.q=commands[0].copy()
            self.robot=SimpleNamespace()
            for side,off in (("left",0),("right",7)):
                for tag in ("jointState","real_jointState"):
                    setattr(self.robot,f"get_{side}_arm_{tag}",lambda off=off:self.q[off:off+7])
        def set_instruction(self,instruction):
            self.instruction=instruction
        def take_action(self,action):
            self.q=np.asarray(action).copy()
            self.scene.step()
            self.take_action_cnt+=1
        def close_env(self,clear_cache=True):
            pass

    class Observer:
        def __init__(self,env):
            self.env=env
        def sample(self):
            result={"tcp_world":{},"grippers":{},"objects":{},"contacts":[]}
            for j,(side,actor) in enumerate(AXES):
                off=j*7
                p=self.env.q[off:off+3].astype(float).tolist()+[1.,0.,0.,0.]
                result["tcp_world"][side]=p
                result["objects"][actor]={"pose":p}
                result["grippers"][side]={"command":float(self.env.q[off+6]),"finger_qpos":[0.,0.]}
            return result
        def initial(self):
            geom={"scale":1.,"contact_points_pose":[np.eye(4).tolist()],"functional_matrix":[np.eye(4).tolist()]}
            return {"state":self.sample(),"actors":{a:{"body":a,"local_reference_data":geom} for _,a in AXES},
                    "grippers":{s:{"driven_contact_bodies":[]} for s,_ in AXES},"missing":{}}
        def observe(self):
            return {**self.sample(),"action_index":self.env.take_action_cnt-1}

    def packet(env,episode,q):
        return {"task":episode["instruction"],"wsp_noise_seed":q,
                "fixture_state":sha(np.ascontiguousarray(env.q).tobytes())}
    def packet_digest(data):
        return {"fixture":data["fixture_state"]}

    ep={"episode_index":0,"instruction":"synthetic instrument check"}
    env=Env()
    env.setup_demo()
    observer=Observer(env)
    initial=observer.initial()
    refs=[{"input_sha256":packet_digest(packet(env,ep,0)), "noise":{"seed":0}}]
    history,actions=[],[]
    native_fk=np.array([arm.forward(x[:6])[0]@arm.tcp_offset for x in commands])
    for arr in commands:
        env.take_action(arr)
        history.append(observer.observe())
        actions.append({"actual_joint_state_after":env.q.tolist(),"state_after":env.q.tolist()})
    refs.append({"input_sha256":packet_digest(packet(env,ep,1)),"noise":{"seed":1}})
    case=SimpleNamespace(seed=1,episode=ep,initial=initial,states=history,actions=actions,
                         source={"setup_python_seed":11,"native_command_sha256":array_sha(commands),"queries":refs})
    with tempfile.TemporaryDirectory(prefix="wsp-geometry-fixture-") as tmp:
        folder=Path(tmp)
        common=(packet,Observer,packet_digest)
        zero=branch_run(case,"original",commands,start,Env,{},folder,native_fk,None,*common)
        other=branch_run(case,"minus",bundles["minus"],start,Env,{},folder,native_fk,zero,*common)
        branch_run(case,"plus",bundles["plus"],start,Env,{},folder,native_fk,zero,*common)
        require(len(zero)==len(other)==50 and all(r["scene_steps"]==1 for r in zero),"substep counter fixture")
        require(all(r["matched_zero_difference"]["exact_recorded_fields"] for r in other[:40]),"prefix differs")
        require(not other[43]["matched_zero_difference"]["exact_recorded_fields"] and
                other[43]["measured_effect_vs_zero"]["right"]["measured_tcp_distance_mm"]==0,"dose or protected arm fixture")
        case.states=list(case.states)
        case.states[7]={**case.states[7],"contacts":[["object/bottle1","fixture_table",1]]}
        bad=folder/"intentional_difference"
        bad.mkdir()
        try:
            branch_run(case,"original",commands,start,Env,{},bad,native_fk,None,*common)
        except ValueError:
            require(not read(bad/"original.receipt.json")["completed"],"failed native receipt lost")
        else:
            raise AssertionError("altered native physics matched")
    print(json.dumps({"status":"synthetic_geometry_and_trace_checks_passed","real_policy_calls":0,
                      "real_scenes":0,"urdf_sha256":fk.URDF_SHA256}))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="operation",required=True)
    f=sub.add_parser("freeze")
    f.add_argument("--seeds",nargs="+",type=int,required=True)
    f.add_argument("--window-start",type=int,required=True)
    f.add_argument("--window-count",type=int,required=True)
    f.add_argument("--repeat-original-first",type=int,default=0,help="Additional OFF reset for the first N frozen scenes")
    r=sub.add_parser("run")
    r.add_argument("--plan-sha256",required=True)
    r.add_argument("--output-dir",type=Path,required=True)
    r.add_argument("--lane-timeout",type=int,default=3600,help="Seconds to wait for the registered simulator lane")
    for p in (f,r):
        p.add_argument("--plan",type=lambda v:Path(v).resolve(),required=True)
        p.add_argument("--runtime-root",type=Path,required=True)
        for option in ("observed-root","observed-capture","observed-audit","development-root","physics-ledger","urdf"):
            p.add_argument("--"+option,type=Path)
    test=sub.add_parser("self-test")
    test.add_argument("--urdf",type=Path,required=True)
    args=parser.parse_args()
    if args.operation=="freeze":
        freeze(args)
    elif args.operation=="run":
        return run(args)
    else:
        self_test(args.urdf)


if __name__=="__main__":
    raise SystemExit(main())
