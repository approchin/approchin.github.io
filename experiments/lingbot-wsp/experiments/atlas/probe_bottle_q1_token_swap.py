#!/usr/bin/env python3
"""Offline same-position Q1 left-wrist token transplants on the unchanged bottle policy."""

import argparse
from collections import Counter
from dataclasses import dataclass
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from analyze_bottle_pregrasp import marker
from audit_capture import audit, audit_development, episodes, matches_commands, replay, timeline
from measure_alarmclock import arms_from_urdf
from probe_bottle_vision import reserve_development_probe, vision_recording
from probe_bottle_wrist_intervention import GUARD_LINES, fingerprint, motion, summarize_motion, tcp
from probe_phase import original_policy
from summarize import CHECKPOINT_SHA, LINGBOT_REVISION, is_sha256, read_object, require, write_report


TASK = "pick_dual_bottles"
ASSETS = ("001_bottle/base13", "001_bottle/base16")
VIEWS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
COHORT = {"observed":"observed_run31", "development":"independent_run34"}
SCHEMA = "wsp-bottle-q1-token-swap-plan-v1"
N = 3


def case_key(spec):
    require(isinstance(spec,dict) and spec.get("cohort") in COHORT and spec.get("task")==TASK
            and type(spec.get("seed")) is int, "Invalid fixed-bottle scene identifier")
    return spec["cohort"], spec["task"], spec["seed"]


def key_id(key):
    return "/".join(map(str,key))


def indices(values):
    require(isinstance(values,list) and values and all(type(i) is int and 0<=i<64 for i in values)
            and len(set(values))==len(values), "Expected distinct 0-based left-wrist token IDs in [0,63]")
    return tuple(sorted(values))


def validate_plan(doc, labels):
    require(doc["schema"]==SCHEMA and isinstance(doc["pairs"],list) and doc["pairs"],"Wrong or empty locked plan")
    pairs={}
    for item in doc["pairs"]:
        pid=item["id"]
        require(isinstance(pid,str) and pid.strip() and pid not in pairs, "Empty or duplicate pair ID")
        role=item["role"]; recv,donor=case_key(item["recipient"]),case_key(item["donor"])
        require(role in ("empty_from_hold","hold_from_hold") and recv!=donor
                and recv in labels and donor in labels, f"Unavailable pair or duplicated scene in {pid}")
        fg,bg=indices(item["foreground"]),indices(item["background"])
        require(len(fg)==len(bg) and not set(fg).intersection(bg), "Foreground/background must be disjoint and equal in area")
        require(labels[donor]=="hold" and labels[recv]==("empty" if role=="empty_from_hold" else "hold"),
                f"Original source states differ for {pid}")
        protects=item.get("protects",[])
        require(isinstance(protects,list) and all(isinstance(p,str) for p in protects)
                and len(set(protects))==len(protects) and (bool(protects)==(role=="hold_from_hold")),
                "Only matched hold controls name the target pairs they protect")
        pairs[pid]={"id":pid,"role":role,"recipient":recv,"donor":donor,"foreground":fg,"background":bg,"protects":protects}
    targets={p["id"] for p in pairs.values() if p["role"]=="empty_from_hold"}
    require(targets, "No target pair was declared")
    covered=set()
    for p in pairs.values():
        for pid in p["protects"]:
            require(pid in targets and p["foreground"]==pairs[pid]["foreground"] and p["background"]==pairs[pid]["background"],
                    f"Hold control {p['id']} does not protect the stated target with identical token locations")
            covered.add(pid)
    require(targets==covered, "Every target requires an explicitly matched hold control")
    represented={p["recipient"] for p in pairs.values() if p["role"]=="empty_from_hold"}
    require(len(represented)==len(targets),"Each predeclared empty scene contributes only one primary comparison")
    omitted={}
    for row in doc.get("unmatched_recipients",[]):
        key=case_key(row["recipient"])
        require(key not in omitted and labels.get(key)=="empty" and isinstance(row.get("reason"),str) and row["reason"].strip(),
                "Invalid explanation for an unmatched empty case")
        omitted[key]=row["reason"]
    require(not represented.intersection(omitted) and represented|set(omitted)=={k for k,v in labels.items() if v=="empty"},
            "A known empty case was omitted without a documented reason")
    return list(pairs.values())


@dataclass
class Member:
    key: tuple
    record: object
    obs: tuple
    proof: dict
    markers: np.ndarray
    bottle_pose: np.ndarray
    actual_tcp: np.ndarray


def physical_at_q1(path):
    from hammer_kinematics import measured_pose
    with gzip.open(path,"rt",encoding="utf-8") as f:
        first=json.loads(next(f))
        require(first["event"]=="initial","Original telemetry lacks scene initialization")
        cfg=first["state"]["actors"]["bottle1"]["local_reference_data"]
        local=np.asarray(cfg["contact_points_pose"],dtype=float)[:,:3,3]*np.asarray(cfg["scale"])
        require(len(local)>0 and np.allclose(local,local[0],atol=1e-7,rtol=0), "Ambiguous left bottle grasp origins")
        seq=[]
        for v in map(json.loads,f):
            if v["event"]=="executed_action" and 49<=v["timestep"]<=52:
                seq.append((v["timestep"],v["state"]))
            if len(seq)==4: break
    require([i for i,_ in seq]==list(range(49,53)), "Three real Q1 actions and their input are required")
    states=[v for _,v in seq]
    marks=np.stack([marker(st,local[0]) for st in states])*1000
    pose=measured_pose(states[0]["objects"]["bottle1"]["pose"])
    tcps=np.asarray([[st["tcp_world"][s] for s in ("left","right")] for st in states],float)
    require(np.isfinite(marks).all() and np.isfinite(tcps).all(),"Invalid source geometry")
    return marks,pose,tcps


def load_inputs(args, doc):
    physical=read_object(args.pregrasp)
    require(physical["schema"]=="wsp-fixed-bottle-first-left-close-v1","Expected the fixed-bottle original physical audit")
    tagged={label:cohort for cohort,label in COHORT.items()}
    phys={}
    for r in physical["scenes"]:
        require(r["cohort"] in tagged,"Unexpected physical cohort")
        key=(tagged[r["cohort"]],TASK,r["seed"])
        require(key not in phys,"Duplicate pregrasp scene")
        phys[key]=r
    counts=Counter(key[0] for key in phys)
    require(counts=={"observed":8,"development":16}, "Expected complete observed and run34 source sets")
    labels={k:("empty" if r["q2_state"]=="empty_left" and not r["official_success"] else
               "hold" if r["q2_state"]=="normal_hold" and r["official_success"] else "other") for k,r in phys.items()}
    require(Counter(labels.values())=={"empty":5,"hold":18,"other":1}, "Unexpected frozen physical class counts")
    pairs=validate_plan(doc,labels)
    old,old_verified=audit(args.original,args.observed_capture,[TASK])
    require(len(old["episodes"])==8 and old["exact_queries"]==old["saved_queries"]>0,
            "Observed packet, scene, noise or executed actions differ from the originals")
    dev,dev_verified=audit_development(args.development_capture,[TASK],34)
    rcpt=read_object(args.development_capture/"collection_receipt.json")
    require(rcpt["complete"] and rcpt["run_seed"]==34 and rcpt["task"]==TASK and rcpt["committed"]==16
            and dev==read_object(args.development_capture/"native_input_audit.json")
            and len(dev["episodes"])==16,"Independent development cohort is incomplete or changed")
    refs={"observed":episodes(args.original/TASK,TASK), "development":episodes(args.development_capture/TASK,TASK)}
    verified={"observed":old_verified,"development":dev_verified}
    wanted={p[endpoint] for p in pairs for endpoint in ("recipient","donor")}
    records={}
    for key in sorted(wanted):
        cohort,task,seed=key
        c=phys[key]
        record=verified[cohort][task,seed,1]
        source,episode=refs[cohort][seed]
        require((episode["scene_parameters"]["{A}"],episode["scene_parameters"]["{B}"]) == ASSETS
                and c["official_success"]==episode["official_success"]==record.episode["official_success"]
                and episode["instruction"]==record.episode["instruction"], f"Assets, source outcome or text differ: {key}")
        files={name:replay.hash_file(source.parent/name) for name in ("episode.json","atlas.json","physics.jsonl.gz","trajectory.jsonl")}
        require(files==c["source_sha256"],f"Source geometry or trajectory differs from pregrasp audit: {key}")
        qt,act=timeline(source)
        srcq=qt[1]; q=record.query
        require(srcq["timestep"]==q["timestep"]==50 and q["input_sha256"]==srcq["input_sha256"]
                and q["noise"]==srcq["noise"] and q["noise"]["shape"]==[1,50,75] and q["noise"]["dtype"]=="torch.bfloat16"
                and is_sha256(q["noise"]["sha256"]),f"Wrong Q1 source receipt: {key}")
        obs=replay.load_observation(record,np)
        count=min(50,episode["timesteps"]-50)
        require(count>=3 and matches_commands([act[i] for i in range(50,50+count)],obs[1]),
                f"Original issued action prefix does not match bit for bit: {key}")
        marks,pose,actual=physical_at_q1(source.parent/"physics.jsonl.gz")
        proof={"scene":key_id(key),"later_q2_class":labels[key],"official_original_success":episode["official_success"],
               "source_sha256":files,"images_and_state_sha256":q["input_sha256"],"noise":q["noise"],
               "native_packet_sha256":replay.hash_file(record.path),"prompt":obs[0]["task"],
               "prompt_sha256":hashlib.sha256(obs[0]["task"].encode()).hexdigest(),
               "native_issued_q1_prefix":count,"returned_commands_sha256":fingerprint(obs[1]),
               "issued_commands_sha256":fingerprint(obs[1][:count]),"original_q1_left_marker_world_mm":marks[0].tolist(),
               "original_q1_measured_tcp_world_xyz_mm":{"left":(actual[0,0,:3]*1000).tolist(),
                                                       "right":(actual[0,1,:3]*1000).tolist()},
               "original_q1_left_grip_state":float(obs[0]["observation.state"][6]),
               "original_q1_right_grip_state":float(obs[0]["observation.state"][13])}
        records[key]=Member(key,record,obs,proof,marks,pose,actual)
    for p in doc["pairs"]:
        for kind in ("recipient","donor"):
            raw=p[kind]
            if "q1_left_wrist_sha256" in raw:
                actual=records[case_key(raw)].proof["images_and_state_sha256"]["observation.images.cam_left_wrist"]
                require(raw["q1_left_wrist_sha256"]==actual, f"The Q1 image used to choose the mask differs: {p['id']}/{kind}")
    return pairs,records,dict(Counter(labels.values()))


def visual_replay(server, torch, device, member, native_tokens=None, donor_tokens=None, slots=()):
    """Return native input tokens while observing or patching only this isolated policy forward."""
    visual=server.vla.model.qwenvl_with_expert.qwenvl.visual
    calls=[]
    def hook(module,inputs,kwargs,output):
        original=vision_recording(module,inputs,kwargs,output)
        tokens=original["tokens"]
        require(original["dtype"]=="torch.bfloat16" and tokens.shape==(3,64,2048), "Unexpected original vision precision")
        calls.append(tokens)
        if native_tokens is None:
            require(donor_tokens is None and not slots,"A treatment needs a verified native reference")
            return None
        require(tokens.tobytes()==native_tokens.tobytes(), "Native tokens changed for identical visual input")
        pos=list(slots)
        patch=donor_tokens[1,pos]
        expected=tokens.copy()
        expected[1,pos]=patch
        replacement=output.clone()
        replacement[[64+i for i in pos]]=torch.as_tensor(patch,device=output.device,dtype=output.dtype)
        actual=replay.tensor_array(replacement).reshape(3,64,2048)
        require(actual.tobytes()==expected.tobytes(), "Changed view, token locations or replacement precision differ")
        return replacement
    handle=visual.register_forward_hook(hook,with_kwargs=True)
    try:
        commands,_=replay.replay_once(server,member.record,member.obs,(),torch,np,device,False)
    finally:
        handle.remove()
    require(len(calls)==1, "Expected exactly one post-merger three-camera encoding per replay")
    return commands,calls[0]


def distances(points, reference):
    return np.linalg.norm(points-reference,axis=1)


def geometry(commands, member, donor_commands, donor, arms):
    pos=lambda arm,block:tcp(arms[arm],block[:N, slice(0,6) if arm=="left" else slice(7,13)])[:,:3,3]*1000
    here,there=pos("left",commands),pos("left",donor_commands)
    translated=there-donor.markers[0]+member.markers[0]
    translated_before=there-donor.markers[:3]+member.markers[:3]
    registered=(there-donor.markers[0]) @ (member.bottle_pose[:3,:3] @ donor.bottle_pose[:3,:3].T).T+member.markers[0]
    displacement=distances(here-member.actual_tcp[0,0,:3]*1000,there-donor.actual_tcp[0,0,:3]*1000)
    return {"left_commanded_tcp_world_xyz_mm":here.tolist(), "normal_donor_native_tcp_world_xyz_mm":there.tolist(),
            "normal_donor_translated_to_recipient_q1_marker_mm":translated.tolist(),
            "distance_to_original_q1_input_marker_mm":distances(here,member.markers[0]).tolist(),
            "distance_to_original_before_each_command_marker_mm":distances(here,member.markers[:3]).tolist(),
            "distance_to_original_after_each_command_marker_mm":distances(here,member.markers[1:4]).tolist(),
            "distance_to_donor_q1_marker_translated_trajectory_mm":distances(here,translated).tolist(),
            "distance_to_donor_original_pre_action_marker_translated_trajectory_mm":distances(here,translated_before).tolist(),
            "distance_to_donor_q1_bottle_orientation_registered_trajectory_mm":distances(here,registered).tolist(),
            "distance_to_unaligned_world_donor_trajectory_mm":distances(here,there).tolist(),
            "distance_between_tcp_motions_relative_to_each_measured_q1_input_mm":displacement.tolist()}


def graft_size(native,donor,ids):
    before=native[1,list(ids)]
    incoming=donor[1,list(ids)]
    delta=incoming.astype(np.float64)-before
    norms=np.linalg.norm(delta,axis=1)
    size=float(np.linalg.norm(delta))
    original_size=float(np.linalg.norm(before.astype(np.float64)))
    return {"actual_tile_count":len(ids),"changed_native_feature_words":int(np.count_nonzero(before.view(np.uint32)!=incoming.view(np.uint32))),
            "per_token_l2":norms.tolist(),"l2_frobenius":size,
            "fraction_of_same_native_region_frobenius":size/original_size if original_size else None,
            "rms_token_l2":float(np.sqrt(np.mean(norms**2)))}


def measure_pair(pair, cases, cached, arms, server, torch, device):
    member,donor=(cases[pair[k]] for k in ("recipient","donor"))
    native,r_tokens=cached[member.key]; donor_native,d_tokens=cached[donor.key]
    masks=pair["foreground"],pair["background"]
    sham,_=visual_replay(server,torch,device,member,r_tokens,r_tokens,tuple(sorted((*masks[0],*masks[1]))))
    require(sham.tobytes()==native.tobytes(),"Same-position self-fill altered original actions")
    actions={"native":native,"self_fill":sham,"donor_native":donor_native}
    base=geometry(native,member,donor_native,donor,arms)
    by_branch={}
    packed={"original_recipient_marker_after_actions49_to52_world_mm":member.markers,
            "original_donor_marker_after_actions49_to52_world_mm":donor.markers,
            "original_recipient_measured_tcp_after_actions49_to52":member.actual_tcp,
            "original_donor_measured_tcp_after_actions49_to52":donor.actual_tcp}
    for label,ids in zip(("foreground","background"),masks):
        commands,_=visual_replay(server,torch,device,member,r_tokens,d_tokens,ids)
        actions[label]=commands
        geom=geometry(commands,member,donor_native,donor,arms)
        gains={k:(np.asarray(before)-geom[k]).tolist() for k,before in base.items() if k.startswith("distance_")}
        all_deltas,metrics=motion(commands,native,arms)
        packed.update({label+"__"+k:v for k,v in all_deltas.items()})
        report={"geometry_steps_50_51_52":geom,"distance_reduction_from_native_mm":gains,
                "token_replacement_size":graft_size(r_tokens,d_tokens,ids),
                "same_noise_native_protection":{"steps_50_51_52":summarize_motion(N,metrics,commands,native),
                    "originally_executed_q1_prefix":summarize_motion(member.proof["native_issued_q1_prefix"],metrics,commands,native),
                    "all_50_returned_commands":summarize_motion(50,metrics,commands,native)}}
        by_branch[label]=report
    k="distance_to_donor_q1_marker_translated_trajectory_mm"
    f=np.array(by_branch["foreground"]["distance_reduction_from_native_mm"][k])
    b=np.array(by_branch["background"]["distance_reduction_from_native_mm"][k])
    m="distance_to_original_q1_input_marker_mm"
    mf=np.array(by_branch["foreground"]["distance_reduction_from_native_mm"][m])
    mb=np.array(by_branch["background"]["distance_reduction_from_native_mm"][m])
    ef,eb=(by_branch[label]["token_replacement_size"]["l2_frobenius"] for label in ("foreground","background"))
    packed.update(actions)
    item={"id":pair["id"],"role":pair["role"],"recipient":key_id(member.key),"donor":key_id(donor.key),
          "same_literal_prompt":member.obs[0]["task"]==donor.obs[0]["task"],
          "normal_donor_has_own_native_noise":True,"foreground":list(masks[0]),"background":list(masks[1]),
          "foreground_to_background_token_delta_norm_ratio":ef/eb if eb else None,
          "protects":pair["protects"],"self_fill_full_action_byte_exact":True,"native_geometry_steps_50_51_52":base,
          "branches":by_branch,"foreground_donor_distance_decreased_each_step":(f>0).tolist(),
          "background_donor_distance_decreased_each_step":(b>0).tolist(),
          "foreground_more_donorward_than_background_each_step":(f>b).tolist(),
          "background_equals_or_exceeds_foreground_donorward_gain_each_step":(b>=f).tolist(),
          "foreground_recipient_marker_distance_decreased_each_step":(mf>0).tolist(),
          "foreground_minus_background_donorward_gain_mm":(f-b).tolist(),
          "foreground_minus_background_recipient_marker_gain_mm":(mf-mb).tolist()}
    return item,packed


def protection_summary(outcomes):
    by_id={x["id"]:x for x in outcomes}
    blocks=[]
    for target in (x for x in outcomes if x["role"]=="empty_from_hold"):
        guards=[g for g in outcomes if target["id"] in g["protects"]]
        detail={}
        for name in [target["id"], *[g["id"] for g in guards]]:
            row=by_id[name]
            detail[name]={branch:{side:measurements["above_descriptive_lines"]
                                  for side,measurements in part["same_noise_native_protection"]["steps_50_51_52"].items()}
                          for branch,part in row["branches"].items()}
        target_sides={target["recipient"],target["donor"]}
        blocks.append({"target":target["id"],"hold_controls":[g["id"] for g in guards],
            "shared_scenes_between_target_and_controls":sorted(target_sides.intersection(
                {x for g in guards for x in (g["recipient"],g["donor"])})),
            "foreground_donorward_steps":target["foreground_donor_distance_decreased_each_step"],
            "background_equal_or_larger_donorward_steps":target["background_equals_or_exceeds_foreground_donorward_gain_each_step"],
            "descriptive_lines_exceeded_first_three":detail})
    return blocks


def run(args):
    document=read_object(args.plan)
    digest=replay.hash_file(args.plan)
    if args.expected_plan_sha256:
        require(is_sha256(args.expected_plan_sha256) and digest==args.expected_plan_sha256,"Locked pair-plan digest differs")
    pairs,cases,counts=load_inputs(args,document)
    out=args.output.resolve()
    require(not out.exists(),"Use a new offline result directory")
    out.mkdir(parents=True)
    control={m["id"]:m["protects"] for m in pairs if m["role"]=="hold_from_hold"}
    summary={"schema":"wsp-bottle-q1-offline-wrist-tile-swap-v1","original_sha256":CHECKPOINT_SHA,
             "lingbot_revision":LINGBOT_REVISION,"pair_plan_sha256":digest,"pair_specification":document,
             "program_sha256":replay.hash_file(Path(__file__)),"action_replay_helper_sha256":replay.hash_file(Path(replay.__file__)),
             "vision_hook_helper_sha256":replay.hash_file(Path(__file__).with_name("probe_bottle_vision.py")),
             "physical_pregrasp_sha256":replay.hash_file(args.pregrasp),"source_role_counts":counts,
             "participants":{key_id(k):m.proof for k,m in cases.items()},"matched_control_links":control,
             "endpoint":{"actual_action_indices":[50,51,52],"donor_alignment":"Translation from donor to recipient original Q1 grasp marker; lower Euclidean distance is more donorward. Bottle-orientation and unaligned values are also reported.",
                "marker_reference":"Q1-input marker after action 49. Also report the recorded pre-action and post-action marker at each original step, fixed in every branch.",
                "guards":"Both wrists compared with that recipient's native commands at identical noise; descriptive lines only. Token replacements match area, not necessarily feature-change magnitude.",
                "descriptive_lines":GUARD_LINES,"replayed_token_coordinate":"0-based raster order within native left wrist, post-spatial-merger; each view contains 64 contextual feature vectors.",
                "causality":"All swaps are offline representation probes. No counterfactual action is executed; closed-loop contact, grasp or success was not tested."},
             "complete":False,"edit_authorized":False,"parameter_changes":0,"new_official_scores":0}
    write_report(summary,out/"plan.json")
    if args.plan_only:
        return summary
    require(args.lingbot_root and args.checkpoint and args.urdf,"A real replay requires original code, checkpoint and URDF")
    arms=arms_from_urdf(args.urdf.resolve())
    if args.reserve_lane:
        reserve_development_probe(args,"bottle_q1_token_swap.pid")
    import torch
    server,device,rev=original_policy(args.lingbot_root.resolve(),args.checkpoint.resolve(),torch)
    require(rev==LINGBOT_REVISION,"Unexpected code revision")
    cached={}
    for key,member in cases.items():
        commands,tokens=visual_replay(server,torch,device,member)
        require(commands.tobytes()==member.obs[1].tobytes(),f"Original full native action block changed: {key}")
        cached[key]=(commands,tokens)
        member.proof.update(native_q1_full_action_byte_exact=True,native_visual_source_dtype="torch.bfloat16",
            native_vision_sha256_per_view={v:fingerprint(tokens[i]) for i,v in enumerate(VIEWS)})
    outcomes=[]
    for index,p in enumerate(pairs):
        item,arrays=measure_pair(p,cases,cached,arms,server,torch,device)
        artifact=out/f"pair_{index:03d}.npz"
        with artifact.open("xb") as f: np.savez_compressed(f,**arrays)
        item.update(artifact=artifact.name,artifact_sha256=replay.hash_file(artifact))
        outcomes.append(item)
        write_report({**summary,"completed_pairs":len(outcomes),"outcomes":outcomes},out/"progress.json")
    result={**summary,"complete":True,"outcomes":outcomes,"target_and_hold_control_readback":protection_summary(outcomes),
            "all_target_fg_donorward_each_of_three":all(all(x["foreground_donor_distance_decreased_each_step"])
                for x in outcomes if x["role"]=="empty_from_hold"),
            "all_target_fg_more_donorward_than_bg_each_of_three":all(all(x["foreground_more_donorward_than_background_each_step"])
                for x in outcomes if x["role"]=="empty_from_hold")}
    write_report(result,out/"result.json")
    return result


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--plan","--pairs",type=Path,required=False)
    cli.add_argument("--pregrasp",type=Path)
    cli.add_argument("--original","--original-root",type=Path)
    cli.add_argument("--observed-capture",type=Path)
    cli.add_argument("--development-capture",type=Path)
    cli.add_argument("--lingbot-root",type=Path)
    cli.add_argument("--checkpoint",type=Path)
    cli.add_argument("--urdf",type=Path)
    cli.add_argument("--output",type=Path)
    cli.add_argument("--expected-plan-sha256")
    cli.add_argument("--plan-only",action="store_true")
    cli.add_argument("--reserve-lane",action="store_true",help="Reserve the validated Colab lane only for a real eligible replay")
    cli.add_argument("--self-test",action="store_true")
    args=cli.parse_args()
    if args.self_test:
        require(not any(getattr(args,k) for k in ("plan","pregrasp","original","observed_capture","development_capture",
                    "lingbot_root","checkpoint","urdf","output")),"Synthetic checks use their own fixture")
        self_test()
        return
    for name in ("plan","pregrasp","original","observed_capture","development_capture","output"):
        require(getattr(args,name) is not None,"Missing --"+name.replace("_","-"))
        setattr(args,name,getattr(args,name).resolve())
    result=run(args)
    if args.plan_only:
        print("Verified Q1 plan:",len(result["pair_specification"]["pairs"]),"locked pairs; no policy replay",flush=True)
    else:
        print("Completed offline Q1 token swaps:",len(result["outcomes"]),"measured pairs; new official scores: 0",flush=True)


def self_test():
    from types import SimpleNamespace
    from unittest.mock import patch
    def key(seed):return {"cohort":"observed","task":TASK,"seed":seed}
    def spec(pid,role,rec,don,guards):
        return {"id":pid,"role":role,"recipient":key(rec),"donor":key(don),"foreground":[0,9],
                "background":[7,63],"protects":guards}
    labels={case_key(key(i)):("empty" if i==0 else "hold") for i in range(4)}
    a=spec("empty","empty_from_hold",0,1,[]);b=spec("guard","hold_from_hold",2,3,["empty"])
    plan={"schema":SCHEMA,"pairs":[a,b]}
    pairs=validate_plan(plan,labels)
    for bad in ([a], [a,{**b,"background":[0,7]}], [a,{**b,"foreground":[1,8]}], [a,{**b,"donor":key(2)}]):
        try: validate_plan({"schema":SCHEMA,"pairs":bad},labels)
        except ValueError: pass
        else: raise AssertionError("Synthetic invalid masks, controls or identity were admitted")
    class Tensor:
        dtype="torch.bfloat16";device="cpu"
        def __init__(self,d):self.d=np.asarray(d)
        @property
        def shape(self):return self.d.shape
        def detach(self):return self
        def float(self):return self
        def cpu(self):return self
        def numpy(self):return self.d
        def tolist(self):return self.d.tolist()
        def prod(self,ax):return self.d.prod(ax)
        def clone(self):return Tensor(self.d.copy())
        def __getitem__(self,k):return Tensor(self.d[k])
        def __setitem__(self,k,v):self.d[k]=v.d
    class Visual:
        spatial_merge_size=2; callback=None
        def register_forward_hook(self,cb,with_kwargs):
            require(with_kwargs and self.callback is None,"Synthetic hook collision")
            self.callback=cb
            return SimpleNamespace(remove=lambda:setattr(self,"callback",None))
    class Arm:
        tcp_offset=np.eye(4)
        def forward(self,angles):
            v=np.eye(4);v[:3,3]=angles[:3];return v,None,None
    vis=Visual();server=SimpleNamespace(vla=SimpleNamespace(model=SimpleNamespace(qwenvl_with_expert=SimpleNamespace(qwenvl=SimpleNamespace(visual=vis)))))
    torch=SimpleNamespace(as_tensor=lambda x,device,dtype:Tensor(x))
    cases={}; native_blocks={}; toks={}
    for i,k in enumerate(labels):
        native_blocks[i]=np.zeros((50,14),np.float32)
        native_blocks[i][:,0]=i*.01
        t=np.zeros((3,64,2048),np.float32);t[1,:,0]=i
        toks[i]=t;poses=np.zeros((4,2,7));poses[:,:,3]=1
        cases[k]=Member(k,i,({"task":"synthetic","observation.state":np.zeros(14)},native_blocks[i],i),
                        {"native_issued_q1_prefix":4},np.zeros((4,3)),np.eye(4),poses)
    def fake_replay(s,record,obs,layers,torch2,np2,device,capture_features):
        require(s is server and obs is cases[case_key(key(record))].obs and obs[2]==record,"Wrong synthetic input or noise")
        orig=Tensor(toks[record].reshape(192,2048))
        changed=vis.callback(vis,(),{"grid_thw":Tensor([[1,16,16]]*3)},orig)
        cmds=native_blocks[record].copy()
        if changed is not None:
            diff=changed.d.reshape(3,64,2048)-toks[record]
            require(not diff[0].any() and not diff[2].any(),"A non-left view changed")
            cmds[:,0]+=diff[1,[0,9],0].sum()*.005
        return cmds,{}
    with patch.object(replay,"replay_once",fake_replay):
        cached={k:visual_replay(server,torch,"cpu",m) for k,m in cases.items()}
        result,arr=measure_pair(pairs[0],cases,cached,{"left":Arm(),"right":Arm()},server,torch,"cpu")
        require(result["self_fill_full_action_byte_exact"] and all(result["foreground_donor_distance_decreased_each_step"])
                and all(result["foreground_more_donorward_than_background_each_step"])
                and np.array_equal(arr["native"],arr["background"]) and arr["foreground"].shape==(50,14)
                and vis.callback is None,"Synthetic hook/FK/mask test failed")
    print("Synthetic plan, sham, same-position patches and three-command FK passed. Actual GPU replays: 0.")


if __name__=="__main__":
    main()
