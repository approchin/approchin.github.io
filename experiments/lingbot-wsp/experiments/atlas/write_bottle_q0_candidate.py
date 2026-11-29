#!/usr/bin/env python3
"""Compile and materialize the single Astra Q0 bottle pilot on CPU, including a bit-reversible patch."""
import argparse
import fcntl
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile

import numpy as np


BASE = "12153da33b2712d1e17a35a334596f205bb95b6dcd6ad8725ef5d27d6d968752"
REV = "fbf10a91df806cb8a5807f8fe1052dc7c6d1d3ef"
STATS = "288596218d01c380c8c8333973898e27cf66eccf61c786965b9bccd8b39e856a"
CONFIGS = {"config.json":"49eb50c482ef102ef39a524556414c7aedb4fb791a443b3b3280049882522437",
           "lingbotvla_cli.yaml":"ac7afeb1c71e31d5b5ba92fa600d783ea7eb339783d66d09ed1b12892645fb4c"}
PREFIX = "model.qwenvl_with_expert.qwen_expert.model."
MLP = PREFIX + "layers.35.mlp."
TASK, UNIT, TOKEN, CALL, TARGET = "pick_dual_bottles",1906,40,9,3500017
PROTECT = [3200009,3200008,3500007,3200013]
ACTIVE = [0,1,2,3,4,5,14,6,7,8,9,10,11,15]
DT = -0.10009765625
EPS = 1e-6
SVD_RCOND = 1e-6
MAX_DESIGN_PREACTIVATION = 4.0


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(8*1024*1024),b""):
            h.update(b)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def publish(path, data):
    text=json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2)+"\n"
    if path.exists():
        check(path.read_text(encoding="utf-8")==text, f"Existing artifact disagrees: {path}")
        return
    with tempfile.NamedTemporaryFile("w",encoding="utf-8",dir=path.parent,delete=False) as s:
        s.write(text); temp=Path(s.name)
    try:
        os.replace(temp,path)
    finally:
        temp.unlink(missing_ok=True)


def recipe(path):
    resp=read(path)
    check(resp["status"]=="completed" and resp["model"].startswith("gpt-6.2-astra")
          and isinstance(resp["id"],str) and resp["id"] and len(resp["output"])==1,
          "Expected one completed original Astra response")
    body=resp["output"][0].strip()
    if body.startswith("```json") and body.endswith("```"):
        body=body[7:-3].strip()
    d=json.loads(body)
    required={"decision":"write_pilot","unit":UNIT,"layer":35,"mode":"gate_up_down",
              "design_call_index":CALL,"design_action_index":TOKEN,"target_seed":TARGET,"protection_seeds":PROTECT}
    check(set(d)==set(required)|{"shift_mm","expected_effect","rationale"} and all(d[k]==v for k,v in required.items()),
          "Astra decision does not match the single fixed bottle pilot")
    check(type(d["shift_mm"]) in (float,int) and math.isfinite(d["shift_mm"]) and 2<=abs(d["shift_mm"])<=4,
          "The signed Astra shift_mm must have magnitude 2–4 mm")
    return d,resp["id"],resp["model"]


def load_capture(probe):
    m=read(probe/"probe_manifest.json")
    check(m["original_sha256"]==BASE and m["lingbot_git"]==REV and 35 in m["raw_layers"],"Wrong original Q0 capture")
    keys=m["raw_signal_keys"]; result={}
    for seed in [TARGET,*PROTECT]:
        rows=[r for r in m["recordings"] if (r["task"],r["scene_seed"],r["chunk_index"])==(TASK,seed,0)]
        check(len(rows)==1 and rows[0]["saved_actions_exact"] and rows[0]["asset_pair"]==["001_bottle/base13","001_bottle/base16"],
              f"Unverified original Q0 capture: {seed}")
        row=rows[0];p=probe/row["activation_artifact"];check(p.parent==probe and digest(p)==row["activation_sha256"],"Trace hash mismatch")
        with np.load(p,allow_pickle=False) as z:
            ids=z["raw_action_token_indices"]; ix=np.flatnonzero(ids==TOKEN)
            check(len(ix)==1 and np.array_equal(ids,np.arange(m["raw_action_token_start"],m["raw_action_token_stop_exclusive"])),
                  "Design action is absent or misindexed")
            x=z[keys["gate_input"]];a=z[keys["down_input"]];r=z[keys["final_norm_input"]];cmd=z["action"]
            check(x.shape==(10,len(ids),768) and a.shape==(10,len(ids),2752) and r.shape==x.shape and cmd.shape==(50,14)
                  and hashlib.sha256(cmd.tobytes()).hexdigest()==row["full_returned_action_f32_sha256"]
                  and hashlib.sha256(z["initial_flow_noise_bytes"].tobytes()).hexdigest()==row["initial_flow_noise_sha256"],
                  "Native shapes, original commands or initial noise differ")
            k=int(ix[0]); result[seed]={"x":x[CALL,k].astype(float),"r":r[CALL,k].astype(float),"old_z":float(a[CALL,k,UNIT]),
                "q":cmd[TOKEN,:6].astype(float),"all_x":x.astype(np.float32),"source":row["activation_sha256"]}
    return result


def bf(x):
    f=np.ascontiguousarray(x,dtype="<f4");bits=f.view("<u4")
    return ((bits + np.uint32(32767) + ((bits>>16)&1)) & np.uint32(0xffff0000)).view("<f4")


def dot_rows(a,b):
    return np.einsum("...i,i->...",a,b,optimize=False)


def native_unit(x,g,u):
    a=bf(dot_rows(x,g)); b=bf(dot_rows(x,u))
    return bf(bf(a/(1+np.exp(-np.clip(a,-80,80))))*b)


def norm_map(r,gamma):
    return gamma*r/np.sqrt(np.mean(r*r)+EPS)


def compile_vectors(cases, tensors, scale, desired_q):
    """One geometric/logit-free linear inverse; no fitted behavior loss or rollout search."""
    focal=cases[TARGET];unit=focal["x"]-np.mean([cases[s]["x"] for s in PROTECT],axis=0)
    contrast_norm=float(np.linalg.norm(unit));check(contrast_norm>0 and np.isfinite(contrast_norm),"Zero native discovery contrast")
    unit/=contrast_norm
    native_projection=float(dot_rows(focal["x"],unit))
    check(native_projection>0,"Frozen discovery input has no positive projection on the specified contrast")
    r=focal["r"];s=np.sqrt(np.mean(r*r)+EPS); width=len(r)
    head=tensors["out"][ACTIVE]; gamma=tensors["gamma"];old_col=tensors["down"].astype(float)
    weighted=head*gamma
    jac=DT*scale[:,None]*(weighted/s-np.outer(dot_rows(weighted,r),r)/(width*s**3))
    goal=np.zeros(len(ACTIVE));goal[:6]=desired_q
    U,singular,Vh=np.linalg.svd(jac,full_matrices=False)
    kept=singular>singular[0]*SVD_RCOND
    dy=np.einsum("di,d->i",Vh[kept],np.einsum("id,i->d",U[:,kept],goal)/singular[kept])
    # z_new * down_new - z_old * down_old = desired pre-norm residual delta.
    needed=dy+focal["old_z"]*old_col
    limit=float(np.linalg.norm(old_col))
    check(limit>0 and np.isfinite(needed).all(),"Invalid donor column or inverse")
    required_z=float(np.linalg.norm(needed))/limit
    # Raising both positive coefficients preserves Astra's one unit direction.
    # Choose the smallest common coefficient >=1 reaching the column budget, up to preactivation 4.
    lo=native_projection; hi=max(lo,MAX_DESIGN_PREACTIVATION)
    def carrier(p): return p*p/(1+math.exp(-p))
    if carrier(lo)>=required_z:
        p=lo
    else:
        for _ in range(56):
            mid=(lo+hi)/2
            if carrier(mid)<required_z:lo=mid
            else:hi=mid
        p=hi
    multiplier=p/native_projection
    gate=bf(multiplier*unit);up=gate.copy()
    z_anchor=float(native_unit(focal["x"],gate,up).item())
    check(np.isfinite(z_anchor) and z_anchor>0,"BF16 anchor carrier is zero")
    proposal=needed/z_anchor; magnitude=float(np.linalg.norm(proposal))
    down=bf(proposal)
    if np.linalg.norm(down.astype(float))>limit:
        down=bf(proposal*(limit/(magnitude*(1+1/256))))
    resultant=float(np.linalg.norm(down.astype(float)))
    check(resultant<=limit*(1+1e-6),"Rounding exceeded the original donor-column budget")
    measures={}
    for seed,case in cases.items():
        z=float(native_unit(case["x"],gate,up).item())
        delta=z*down-case["old_z"]*old_col
        output=DT*scale*dot_rows(head,norm_map(case["r"]+delta,gamma)-norm_map(case["r"],gamma))
        z_window=native_unit(case["all_x"],gate,up)
        measures[str(seed)]={"baseline_unit":case["old_z"],"projection_on_unit_contrast":float(dot_rows(case["x"],unit)),
            "replaced_bf16_unit_anchor":z,"replaced_unit_rms_whole_recorded_window":float(np.sqrt(np.mean(z_window.astype(float)**2))),
            "replaced_unit_peak_whole_recorded_window":float(np.abs(z_window).max()),"single_final_call_joint_or_gripper_shift":output.tolist()}
    return {"gate":gate,"up":up,"down":down},{"contrast_l2":contrast_norm,"positive_gate_and_up_multiplier":multiplier,
        "gate_up_anchor_design_preactivation":p,"gate_up_anchor_preactivation_limit":MAX_DESIGN_PREACTIVATION,
        "gate_up_bf16_row_norm":float(np.linalg.norm(gate.astype(float))),"down_limit_original_bf16_norm":limit,
        "unbounded_down_column_norm":magnitude,"written_down_bf16_norm":resultant,"min_norm_residual_l2":float(np.linalg.norm(dy)),
        "jacobian_singular_values":singular.tolist(),"jacobian_retained_rank":int(sum(kept)),
        "svd_relative_cutoff":SVD_RCOND,"target_active_coordinates":goal.tolist(),"active_outputs_in_robot_order":ACTIVE,
        "design_euler_dt_bf16":DT,"anchor_and_protection_fixed_path_projections":measures}


def tensor_views(base):
    def view(name,shape):
        t=base.tensors[name]
        check(t.shape==shape, f"Wrong shape for {name}")
        return np.memmap(base.model,dtype="<f4",mode="r",offset=t.start,shape=shape)
    return {"gate":view(MLP+"gate_proj.weight",(2752,768))[UNIT].copy(),
            "up":view(MLP+"up_proj.weight",(2752,768))[UNIT].copy(),
            "down":bf(view(MLP+"down_proj.weight",(768,2752))[:,UNIT]).astype(float),
            "gamma":bf(view(PREFIX+"norm.weight",(768,))).astype(float),
            "out":bf(view("model.action_out_proj.weight",(75,768))).astype(float)}


def plan_payload(vectors, expected=BASE, unit=UNIT):
    ops=[]
    for kind in ("gate","up","down"):
        axis=0 if kind!="down" else 1
        entries=[{"index":[unit,j] if axis==0 else [j,unit],"value":float(v)} for j,v in enumerate(vectors[kind])]
        ops.append({"tensor":MLP+kind+"_proj.weight","op":"sparse_set","entries":entries,
                    "reason":"One locked SwiGLU donor: two input rows follow the same normalized discovery contrast; one bounded physical readout column."})
    return {"version":1,"base_sha256":expected,"description":"Astra Q0 fixed dual-bottle local hand-Y weight-only pilot","edits":ops}


def core(phase2):
    sys.path.insert(0,str(phase2.resolve()))
    import weight_edit as weights
    import weight_delta as deltas
    check(Path(weights.__file__).resolve().parent==phase2.resolve() and Path(deltas.__file__).resolve().parent==phase2.resolve(),
          "Unexpected weight writer module")
    return weights,deltas


def materialize(weights,deltas,base,out,plan):
    checkpoint=out/"checkpoint";patch=out/"candidate_delta.npz";plan_file=out/"edit_plan.json"
    publish(plan_file,plan)
    if not checkpoint.exists():
        weights.edit_checkpoint(argparse.Namespace(command="apply",base_dir=base,output_dir=checkpoint,plan=plan_file))
    er=read(checkpoint/weights.RECEIPT)
    check(er["plan_sha256"]==digest(plan_file) and er["base"]["files"][weights.MODEL]["sha256"]==plan["base_sha256"],
          "Existing checkpoint does not represent this prescription")
    if not patch.exists():
        packed=deltas.pack(argparse.Namespace(base_dir=base,candidate_dir=checkpoint,output=patch))
    else:
        verified=weights.verify(argparse.Namespace(output_dir=checkpoint,base_dir=base))
        with np.load(patch,allow_pickle=False) as f:
            meta=json.loads(f["metadata"].tobytes())
            check(meta["source_edit_receipt_sha256"]==digest(checkpoint/weights.RECEIPT)
                  and len(f["changes"])==meta["change_count"],"Existing patch differs from candidate receipt")
        packed={"patch_sha256":digest(patch),"patch_bytes":patch.stat().st_size,"changed_words":meta["change_count"],
                "base_sha256":verified["rollback_model"]["sha256"],"edited_sha256":verified["edited_model"]["sha256"]}
    receipt={"base_sha256":packed["base_sha256"],"edited_sha256":packed["edited_sha256"],
             "patch_sha256":packed["patch_sha256"],"patch_bytes":packed["patch_bytes"],"changed_words":packed["changed_words"],
             "checkpoint_dir":str(checkpoint),"delta":str(patch),"tensors":er["tensor_diffs"],"totals":er["totals"]}
    return receipt


def run(args):
    from measure_alarmclock import arms_from_urdf
    from replay_bottle_precontact_geometry import left_limits,shift_tcp
    base=args.checkpoint.resolve();out=args.output.resolve();probe=args.probe.resolve()
    check(base!=out and not out.is_relative_to(base) and not base.is_relative_to(out),"Keep the candidate outside the original")
    decision,response_id,model=recipe(args.astra_recipe)
    check(digest(args.stats)==STATS,"Wrong original _rep normalization statistics")
    for name,h in CONFIGS.items():check(digest(base/name)==h,f"Official config hash differs: {name}")
    cases=load_capture(probe);arm=arms_from_urdf(args.urdf)["left"];limits=left_limits(args.urdf)
    target_q=cases[TARGET]["q"]
    shifted=shift_tcp(arm,limits,target_q,decision["shift_mm"]/1000.)
    shifted=shifted[0] if isinstance(shifted,tuple) else shifted
    desired=np.asarray(shifted,dtype=float)-target_q
    norm=read(args.stats)["norm_stats"]
    armstats,effstats=(norm[n] for n in ("action.arm.position","action.effector.position"))
    def scale(v):
        return (np.asarray(v["q99"],dtype=float)-np.asarray(v["q01"],dtype=float)+1e-6)/2
    ar=scale(armstats);gr=scale(effstats)
    scales=np.r_[ar[:6],gr[0],ar[6:12],gr[1]]
    weights,deltas=core(args.phase2_dir)
    origin=weights.checkpoint(base);tensors=tensor_views(origin)
    vectors,math_info=compile_vectors(cases,tensors,scales,desired)
    for k,r in math_info["anchor_and_protection_fixed_path_projections"].items():
        q=cases[int(k)]["q"];old_pose=arm.forward(q)[0]@arm.tcp_offset
        qnext=q+np.asarray(r["single_final_call_joint_or_gripper_shift"])[:6]
        next_pose=arm.forward(qnext)[0]@arm.tcp_offset
        r["single_final_call_left_hand_delta_local_mm"]=(old_pose[:3,:3].T@(next_pose[:3,3]-old_pose[:3,3])*1000).tolist()
    math_info.update({"source_original_gate_row_bf16_norm":float(np.linalg.norm(bf(tensors["gate"]).astype(float))),
                      "source_original_up_row_bf16_norm":float(np.linalg.norm(bf(tensors["up"]).astype(float)))})
    out.mkdir(parents=True,exist_ok=True)
    with (out/".writer.lock").open("a") as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        design={"schema":"wsp-bottle-q0-astra-pilot-design-v1","base_sha256":BASE,"astra_response_id":response_id,
                "astra_model":model,"astra_response_sha256":digest(args.astra_recipe),"decision":decision,
                "source_probe_manifest_sha256":digest(probe/"probe_manifest.json"),"source_npz":{str(k):v["source"] for k,v in cases.items()},
                "compiler_sha256":digest(Path(__file__)),"urdf_sha256":digest(args.urdf),"stats_sha256":STATS,
                "intended_local_y_mm":decision["shift_mm"],"intended_left_joint_displacement_rad":desired.tolist(),
                "single_analytic_compile":math_info,"interpretation":"Frozen last-Euler anchor approximation. Full native multi-Euler action changes and closed-loop outcomes require measurement."}
        publish(out/"design_receipt.json",design)
        result=materialize(weights,deltas,base,out,plan_payload(vectors))
        result.update({"schema":"wsp-bottle-q0-astra-pilot-materialization-v1","response_id":response_id,"desired_local_y_mm":decision["shift_mm"],
                       "design_receipt_sha256":digest(out/"design_receipt.json"),"software_only_runtime_rules":False,"checkpoint_trained":False})
        publish(out/"candidate_receipt.json",result)
    print(json.dumps({k:result[k] for k in ("edited_sha256","patch_sha256","changed_words","desired_local_y_mm","checkpoint_dir")}),flush=True)


def main():
    default=Path(__file__).resolve().parents[1]/"phase2"
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase2-dir",type=Path,default=default)
    for key in ("probe","checkpoint","astra-recipe","stats","output"):p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--urdf","--kinematics",dest="urdf",type=Path,required=True)
    run(p.parse_args())


if __name__=="__main__": main()
