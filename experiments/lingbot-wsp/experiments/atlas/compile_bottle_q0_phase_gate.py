#!/usr/bin/env python3
"""Plan the second original-based bottle pilot on CPU. Keep v1 up/down; solve one static gate."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

import write_bottle_q0_candidate as v1
from measure_alarmclock import arms_from_urdf


V1_ID = "0a6149874e56a93b353810b2343853377f5dc38ae75ff4987de4ac62ffc2aa53"
V1_PLAN = "107042c6cc983bee7cf5788263b58695264c605de1abbee66cd209b6cc189bec"
RIDGE_FRACTION = 1e-6  # of the largest weighted Gram eigenvalue
SEEDS = [v1.TARGET, *v1.PROTECT]
WINDOW = (40, 47)
DEFAULT_SHIFT_MM = -2.0


def digest_array(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def first_candidate(path):
    receipt = v1.read(path)
    plan = receipt["plan"]
    encoded = (json.dumps(plan, ensure_ascii=False, allow_nan=False, indent=2)+"\n").encode()
    v1.check(receipt["plan_sha256"] == V1_PLAN == hashlib.sha256(encoded).hexdigest()
             and plan["base_sha256"] == v1.BASE
             and receipt["output"]["files"]["model.safetensors"]["sha256"] == V1_ID
             and receipt["base"]["files"]["model.safetensors"]["sha256"] == v1.BASE,
             "Expected the measured first candidate and original receipt")
    channels = {}
    for part in plan["edits"]:
        name = part["tensor"]
        kind = next((k for k in ("gate", "up", "down") if name == v1.MLP+k+"_proj.weight"), None)
        v1.check(kind and kind not in channels and part["op"]=="sparse_set" and len(part["entries"])==768,
                 "Unexpected v1 sparse operation")
        points = {tuple(x["index"]):x["value"] for x in part["entries"]}
        indices = [(i,v1.UNIT) if kind=="down" else (v1.UNIT,i) for i in range(768)]
        v1.check(set(points)==set(indices),"Wrong donor coordinates")
        channels[kind]=np.asarray([points[i] for i in indices],dtype="<f4")
        v1.check(np.isfinite(channels[kind]).all() and
                 np.array_equal(v1.bf(channels[kind]).view(np.uint32),channels[kind].view(np.uint32)),
                 "The fixed v1 factor must already be BF16-representable")
    v1.check(set(channels)=={"gate","up","down"},"Incomplete v1 recipe")
    return receipt, channels


def read_full(probe):
    manifest=v1.read(probe/"probe_manifest.json")
    v1.check(manifest["original_sha256"]==v1.BASE and manifest["lingbot_git"]==v1.REV
             and manifest.get("raw_action_token_start",0)==0 and manifest.get("raw_action_token_count",manifest.get("terminal_action_tokens"))==50
             and 35 in manifest["raw_layers"],"Need original full50 Q0 expert inputs")
    names=manifest.get("raw_signal_keys",{k:k for k in ("gate_input","down_input","final_norm_input")})
    data={}
    for seed in SEEDS:
        rows=[r for r in manifest["recordings"] if (r["task"],r["scene_seed"],r["chunk_index"])==(v1.TASK,seed,0)]
        v1.check(len(rows)==1 and rows[0]["saved_actions_exact"] and rows[0]["timestep"]==0
                 and rows[0]["asset_pair"]==["001_bottle/base13","001_bottle/base16"],f"Native Q0 receipt differs: {seed}")
        r=rows[0]; path=probe/r["activation_artifact"]
        v1.check(path.parent==probe and v1.digest(path)==r["activation_sha256"],"Activation hash mismatch")
        with np.load(path,allow_pickle=False) as z:
            x=z[names["gate_input"]]; h=z[names["final_norm_input"]]; down=z[names["down_input"]];q=z["action"]
            v1.check(x.shape==h.shape==(10,50,768) and q.shape==(50,14) and q.dtype==np.float32,
                     "Invalid Q0 gate/residual/command dimensions")
            if down.shape==(10,50,2752):
                native=down[:,:,v1.UNIT]
            else:
                v1.check(down.shape==(10,50) and r.get("down_input_unit_zero_based")==v1.UNIT,
                         "A reduced donor trace must identify native unit 1906")
                native=down
            v1.check(np.isfinite(x).all() and np.isfinite(h).all() and np.isfinite(native).all() and np.isfinite(q).all(),
                     "Nonfinite original trace")
            v1.check(digest_array(q)==r["full_returned_action_f32_sha256"],"Full original action bytes differ")
            v1.check("raw_action_token_indices" in z and np.array_equal(z["raw_action_token_indices"],np.arange(50)),
                     "All 50 explicit action token indices are required")
            v1.check("initial_flow_noise_bytes" in z,"Original BF16 initial noise bytes are required")
            noise=z["initial_flow_noise_bytes"]
            v1.check(noise.dtype==np.uint8 and noise.nbytes==2*50*75
                     and digest_array(noise)==r["initial_flow_noise_sha256"],"Initial BF16 noise shape or hash mismatch")
            data[seed]={"x":x.astype(float),"r":h.astype(float),"z0":native.astype(float),"q":q.astype(float),
                        "activation_sha256":r["activation_sha256"],"noise_sha256":r["initial_flow_noise_sha256"],
                        "q0_action_sha256":r["full_returned_action_f32_sha256"]}
    return data


def pose_system(q, arms):
    """Map 14 wire coordinates to local xyz mm, 100 mm/rad orientation and nominal 55 mm grip units."""
    n=len(q);jac=np.zeros((n,14,14)); native={}
    for side,off in (("left",0),("right",7)):
        arm=arms[side]; poses=[]
        for t in range(n):
            link,o,a=arm.forward(q[t,off:off+6])
            pose=link@arm.tcp_offset; poses.append(pose)
            rot=pose[:3,:3].T
            jac[t,off:off+3,off:off+6]=1000*rot@np.cross(a,pose[:3,3]-o).T
            jac[t,off+3:off+6,off:off+6]=100*rot@a.T
            jac[t,off+6,off+6]=55.
        native[side]=np.stack(poses)
    return jac,native


def rmsnorm(rows, gamma):
    return rows*gamma/np.sqrt(np.mean(rows**2,axis=-1,keepdims=True)+v1.EPS)


def project_head(v, head):
    return np.einsum("kh,eth->etk",head,v,optimize=False)


def frozen_path(case, gate, factors, tensors, scales):
    """Exact nonlinear RMS response on frozen original states, and smooth tangent in the gate row."""
    x,r=case["x"],case["r"]
    pg=v1.bf(v1.dot_rows(x,gate)).astype(float)
    up=v1.bf(v1.dot_rows(x,factors["up"])).astype(float)
    sig=1/(1+np.exp(-np.clip(pg,-80,80)))
    z=v1.bf(v1.bf(pg*sig)*up).astype(float)
    r1=r+z[:,:,None]*factors["down"]-case["z0"][:,:,None]*tensors["down"]
    gamma=tensors["gamma"];head=tensors["out"][v1.ACTIVE]
    amount=v1.DT*scales*project_head(rmsnorm(r1,gamma)-rmsnorm(r,gamma),head).sum(0)
    return amount, (r1, sig*(1+pg*(1-sig))*up)


def design_block(case, factors, tensors, scales, arms, target, shift_mm=DEFAULT_SHIFT_MM):
    current,(r1,u_slope)=frozen_path(case,factors["gate"],factors,tensors,scales)
    col=factors["down"]
    scale=np.sqrt(np.mean(r1**2,axis=-1,keepdims=True)+v1.EPS)
    dot=np.einsum("eth,h->et",r1,col,optimize=False)
    norm_derivative=tensors["gamma"]/scale*(col-r1*dot[:,:,None]/(r1.shape[2]*scale**2))
    slope=v1.DT*scales*project_head(norm_derivative,tensors["out"][v1.ACTIVE])*u_slope[:,:,None]
    # Sum all ten Euler calls before fitting. No requested token mask exists in the exported weight.
    raw_jac=np.einsum("etk,eth->tkh",slope,case["x"],optimize=False)
    geometry,poses=pose_system(case["q"],arms)
    J=np.einsum("tij,tjh->tih",geometry,raw_jac,optimize=False)
    reference=np.einsum("tij,tj->ti",geometry,current,optimize=False)
    goal=np.zeros_like(reference)
    if target:
        lo,hi=WINDOW
        envelope=np.sin(np.pi*np.arange(1,hi-lo+1)/(hi-lo+1))**2
        goal[lo:hi,1]=shift_mm*envelope/envelope.max()
    # Solve absolute g with local residual g-g1. Each protected scene has total mass 1.
    b=goal-reference+np.einsum("tih,h->ti",J,factors["gate"],optimize=False)
    weight=np.full(50,1/50.)
    if target:
        weight[:40]=1/40.
        weight[40:47]=1/7.
        weight[47:]=1/3.
    w=np.sqrt(weight)
    return (J*w[:,None,None]).reshape(-1,J.shape[-1]),(b*w[:,None]).ravel(),poses


def constrained_ridge(A,b,cap):
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        H=A.T@A; rhs=A.T@b
    v1.check(np.isfinite(H).all() and np.isfinite(rhs).all(),"Nonfinite physical normal equations")
    eig,V=np.linalg.eigh((H+H.T)/2)
    eig=np.maximum(eig,0.);top=float(eig[-1]);v1.check(top>0 and cap>0,"No available frozen gate sensitivity")
    ridge=top*RIDGE_FRACTION
    p=np.einsum("ij,i->j",V,rhs,optimize=False)
    raw=p/(eig+ridge)
    mu=0.
    if np.linalg.norm(raw)>cap:
        lo,hi=0.,max(top,np.linalg.norm(rhs)/cap)
        for _ in range(64):
            mid=(lo+hi)/2
            if np.linalg.norm(p/(eig+ridge+mid))>cap:lo=mid
            else:hi=mid
        mu=hi
    g=np.einsum("ij,j->i",V,p/(eig+ridge+mu),optimize=False)
    actual=v1.bf(g)
    if np.linalg.norm(actual.astype(float))>cap:
        actual=v1.bf(g*(cap/((1+1/256)*np.linalg.norm(g))))
    v1.check(np.isfinite(actual).all() and np.linalg.norm(actual.astype(float))<=cap*(1+1e-6),
             "The projected gate exceeded the original pilot norm bound")
    return actual,{"gram_largest_eigenvalue":top,"ridge":ridge,"ridge_fraction":RIDGE_FRACTION,
        "norm_dual_multiplier":mu,"unconstrained_gate_norm":float(np.linalg.norm(raw)),
        "effective_gram_rank_above_ridge":int((eig>ridge).sum()),"v1_gate_norm_cap":cap,
        "v2_bf16_gate_norm":float(np.linalg.norm(actual.astype(float)))}


def physical_summary(case,factors,tensors,scales,arms,poses,gate):
    dq,_=frozen_path(case,gate,factors,tensors,scales)
    out={}
    for side,off in (("left",0),("right",7)):
        x=[]
        for i,q in enumerate(case["q"]):
            arm=arms[side];p=arm.forward(q[off:off+6]+dq[i,off:off+6])[0]@arm.tcp_offset
            before=poses[side][i]
            x.append(before[:3,:3].T@(p[:3,3]-before[:3,3])*1000)
        x=np.asarray(x)
        out[side]={"max_tcp_norm_mm_tokens_0_39":float(np.linalg.norm(x[:40],axis=1).max()),
            "max_tcp_norm_mm_tokens_47_49":float(np.linalg.norm(x[47:],axis=1).max()),
            "max_tcp_norm_mm_all50":float(np.linalg.norm(x,axis=1).max()),
            "t0_local_xyz_mm":x[0].tolist(),"t40_to_46_local_xyz_mm":x[40:47].tolist(),
            "max_clipped_grip_diff_all50":float(np.max(abs(np.clip(case["q"][:,off+6]+dq[:,off+6],0,1)-np.clip(case["q"][:,off+6],0,1))))}
    return out


def run(args):
    out=args.output.resolve();base_dir=args.checkpoint.resolve();probe=args.probe.resolve()
    v1.check(-4.0<=args.shift_mm<=-2.0,"The registered peak hand-Y shift must be in [-4,-2] mm")
    v1.check(out!=base_dir and not out.is_relative_to(base_dir) and not base_dir.is_relative_to(out),
             "Plan output must be separate from the original model")
    receipt,fac=first_candidate(args.v1_edit_receipt)
    v1.check(v1.digest(args.stats)==v1.STATS,"Wrong original normalization")
    for name,h in v1.CONFIGS.items():v1.check(v1.digest(base_dir/name)==h,"Original model config differs")
    phase2=args.phase2_dir.resolve();sys.path.insert(0,str(phase2));import weight_edit
    v1.check(Path(weight_edit.__file__).resolve().parent==phase2,"Wrong legacy CPU reader")
    base=weight_edit.checkpoint(base_dir)
    source=receipt["base"]
    v1.check(base.size==source["files"]["model.safetensors"]["bytes"] and base.header_sha256==source["header_with_length_sha256"],
             "Original model header/length differs from the official v1 build receipt")
    tensors=v1.tensor_views(base)
    stats=v1.read(args.stats)["norm_stats"]
    def qscale(a):return (np.asarray(a["q99"],float)-np.asarray(a["q01"],float)+1e-6)/2
    ar=qscale(stats["action.arm.position"]);gr=qscale(stats["action.effector.position"]);scales=np.r_[ar[:6],gr[0],ar[6:12],gr[1]]
    arms=arms_from_urdf(args.urdf)
    cases=read_full(probe); blocks=[];labels=[];poses={}
    for s in SEEDS:
        A,b,poses[s]=design_block(cases[s],fac,tensors,scales,arms,s==v1.TARGET,args.shift_mm);blocks.append(A);labels.append(b)
    new,solve=constrained_ridge(np.concatenate(blocks),np.concatenate(labels),float(np.linalg.norm(fac["gate"].astype(float))))
    sparse=v1.plan_payload({**fac,"gate":new})
    sparse["description"]="Bottle Q0 temporal v2: gate-row recompile on the original; v1 up row and down column are bit-identical."
    for item in sparse["edits"]:
        item["reason"]=("Single frozen-path physical ridge gate: suppress early/native protected commands; preserve a 40-46 hand-Y window."
                           if ".gate_proj." in item["tensor"] else "Retain the corresponding v1 donor vector bit for bit.")
    v1.check(sparse["edits"][1]["entries"]==receipt["plan"]["edits"][1]["entries"]
             and sparse["edits"][2]["entries"]==receipt["plan"]["edits"][2]["entries"],"V1 carrier or actuator changed")
    v1.check(not np.array_equal(new.view(np.uint32),fac["gate"].view(np.uint32)),"The BF16 gate did not change")
    out.mkdir(parents=True,exist_ok=True)
    v1.publish(out/"edit_plan.json",sparse)
    checks={}
    for seed in SEEDS:
        checks[str(seed)]={label:physical_summary(cases[seed],fac,tensors,scales,arms,poses[seed],g)
                             for label,g in (("v1",fac["gate"]),("v2",new))}
    v1.publish(out/"frozen_path_diagnostics.json",checks)
    report={"schema":"wsp-bottle-q0-phase-gate-plan-v2","original_sha256":v1.BASE,"v1_checkpoint_sha256":V1_ID,
        "v1_plan_sha256":V1_PLAN,"v1_edit_receipt_sha256":v1.digest(args.v1_edit_receipt),
        "probe_manifest_sha256":v1.digest(probe/"probe_manifest.json"),"source_q0":{str(k):dict((a,cases[k][a]) for a in
        ("activation_sha256","q0_action_sha256","noise_sha256")) for k in SEEDS},"compiled_only":True,"weight_files_created":0,
        "compiler_sha256":v1.digest(Path(__file__)),"plan_sha256":v1.digest(out/"edit_plan.json"),
        "diagnostics_sha256":v1.digest(out/"frozen_path_diagnostics.json"),"urdf_sha256":v1.digest(args.urdf),
        "stats_sha256":v1.STATS,"unit":v1.UNIT,"layer":35,"only_new_factor_relative_to_v1":"gate_proj row 1906",
        "unchanged_up_and_down_vs_v1":True,"gate_changed_BF16_words_vs_v1":int(np.count_nonzero(new!=fac["gate"])),
        "physical_prescription":{"fit_seed":v1.TARGET,"protection_seeds":v1.PROTECT,"target_token_interval_half_open":list(WINDOW),
                  "peak_hand_y_mm":args.shift_mm,"envelope":"sin(pi * [1..7]/8)^2, normalized to peak one",
                  "weights":"Each of target 0..39, 40..46, 47..49 and each of four full protection scenes has total row-group weight one. Local orientation weight 100 mm/rad; normalized grip weight 55 mm.",
                  "mode":"Single norm-constrained regularized least squares on native states linearized at v1. No rollout rewards, no phase input, no external corrector; native BF16 frozen-path effects are approximations."},
        "matrix":solve,"integrity":"Official base SHA from existing v1 receipt; header, length and configs rechecked here. Full source SHA must be verified by the materializer before publication."}
    v1.publish(out/"design_receipt.json",report)
    print(json.dumps({k:report[k] for k in ("compiled_only","plan_sha256","gate_changed_BF16_words_vs_v1","weight_files_created")}),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan-only",action="store_true",required=True)
    p.add_argument("--shift-mm",type=float,default=DEFAULT_SHIFT_MM,help="Registered peak hand-local Y in mm, inclusive range [-4,-2].")
    for key in ("probe","checkpoint","v1-edit-receipt","stats","urdf","output"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--phase2-dir",type=Path,default=Path(__file__).resolve().parents[1]/"phase2")
    run(p.parse_args())


if __name__=="__main__":
    main()
