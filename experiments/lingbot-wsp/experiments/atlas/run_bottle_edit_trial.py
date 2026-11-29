#!/usr/bin/env python3
"""Run a new candidate in closed loop on previously scored fixed-bottle Development scenes.

The reference is the audited complete original rollout. The candidate gets its
own simulator reset and official expert acceptance. The first policy request
must match its original counterpart before inference. The original policy port
is never contacted. Start the verified candidate server on its dedicated port.
"""

import argparse
from contextlib import contextmanager
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import socket
import sys
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import hammer_kinematics as fk
import replay_bottle_precontact_geometry as source
import run_locked_scene as one
import run_sweep
from screen_bottle_development import EVIDENCE_FILES, load_frames
from summarize import is_sha256, read_object, require, write_report


TASK = "pick_dual_bottles"
MARKER = "bottle_weight_edit_trial.pid"
SERVER_MARKER = "bottle_weight_candidate_server.pid"
SCHEMA = "wsp-observed-bottle-weight-trial-v1"
DEFAULT_SEEDS = (3500017, 3200009)  # Observed target and protection, in that order.
paired = source.baseline.paired


def verify_candidate_receipt(path, digest):
    if path is None:
        return None
    outer = read_object(path)
    if (recipe := outer.get("frozen_public_recipe")) is not None:
        manifest = read_object(Path(__file__).resolve().parents[1] / "recipes" / "manifest.json")
        entry = manifest["recipes"][recipe]
        require(outer["base"]["files"]["model.safetensors"]["sha256"] == paired.SOURCE_SHA
                and outer["output"]["files"]["model.safetensors"]["sha256"] == digest
                and entry["model_sha256"] == digest and outer["plan_sha256"] == entry["patch_sha256"],
                "Public recipe and reconstructed checkpoint receipts disagree")
        return {"compiler_receipt_sha256": source.file_sha(path),
                "materialization_receipt_sha256": source.file_sha(path), "patch_sha256": entry["patch_sha256"]}
    require(outer["base_sha256"] == paired.SOURCE_SHA and outer["edited_sha256"] == digest,
            "candidate compiler receipt identifies a different arm")
    inner_path = path.parent/"checkpoint/weight_edit_receipt.json"
    inner = read_object(inner_path)
    require(inner["base"]["files"]["model.safetensors"]["sha256"] == paired.SOURCE_SHA
            and inner["output"]["files"]["model.safetensors"]["sha256"] == digest,
            "materialization and compiler receipts disagree")
    delta_path = path.parent/"candidate_delta.npz"
    require(source.file_sha(delta_path) == outer["patch_sha256"], "reversible delta digest differs")
    # The separate paired server hashes the entire checkpoint before serving;
    # do not read a multi-GB weight file a second time on the simulator.
    return {"compiler_receipt_sha256": source.file_sha(path), "materialization_receipt_sha256": source.file_sha(inner_path),
            "patch_sha256":outer["patch_sha256"]}


def first_query_gate(case, variant, model_digest):
    q = case.source["queries"][0]
    return {"schema":"wsp-development-bottle-before-first-policy-call-v1","task":TASK,
            "actual_seed":case.seed,"setup_episode_index":case.episode["episode_index"],
            "initial_input_sha256":q["input_sha256"],
            "instruction_sha256":hashlib.sha256(case.episode["instruction"].encode()).hexdigest(),
            "first_chunk_flow_seed":q["noise"]["seed"], "source_episode_sha256":case.source["original_sha256"]["episode.json"],
            "variant":variant,"model_sha256":model_digest}


@contextmanager
def candidate_lane(dirs, ref, seconds):
    root = dirs["runtime"]/"failure_atlas"
    control = root/"bottle_weight_trial_controller"
    control.mkdir(exist_ok=True)
    marker = root/MARKER
    until = time.monotonic()+seconds
    with ref.run_lock(control):
        if marker.is_file():
            pid = int(marker.read_text().strip())
            try:
                argv = (Path("/proc")/str(pid)/"cmdline").read_bytes().split(b"\0")
            except FileNotFoundError:
                argv = []
            require(not any(Path(os.fsdecode(v)).name==Path(__file__).name for v in argv if v),
                    "another candidate trial owns this lane")
            marker.unlink()
        # The candidate server and its own simulator share this reservation.
        # Reuse the scheduler's actual roster for all other work. Do not
        # remove or rewrite the serving process's marker while checking.
        class OtherMarkers:
            def __truediv__(self, name):
                return Path(os.devnull) if name==SERVER_MARKER else root/name
        while run_sweep.development_lane_in_use(OtherMarkers()):
            require(time.monotonic()<until,"existing Development workload still holds the simulator lane")
            time.sleep(min(10,max(.1,until-time.monotonic())))
        try:
            source.native.reserve_lane(dirs["runtime"],until,MARKER)
            yield
        finally:
            if marker.is_file() and marker.read_text().strip()==str(os.getpid()):
                marker.unlink()


def wait_for_candidate(port, seconds):
    until = time.monotonic() + seconds
    while time.monotonic() < until:
        with socket.socket() as client:
            client.settimeout(0.4)
            if client.connect_ex(("127.0.0.1", port)) == 0:
                return
        time.sleep(1)
    raise TimeoutError("Candidate service did not become ready")


def human_endpoint(initial, state):
    result = {}
    for side,name in source.AXES:
        point = source.marker(state,initial,name,"contact_points_pose")
        func = source.marker(state,initial,name,"functional_matrix")
        actual_z = func[2]
        body = initial["actors"][name]["body"]
        fingers = set(initial["grippers"][side]["driven_contact_bodies"])
        n = len({v for row in state["contacts"] if body in row[:2] and row[2]>0 for v in row[:2] if v in fingers})
        result[side] = {"marker":point,"functional":func,"fingers":n,
                        "physical_finger_qpos_mm":np.asarray(state["grippers"][side]["finger_qpos"])*1000,
                        "goal":bool(actual_z>.89 and np.all(abs(func[:2]-[(-.06 if side=="left" else .06),-.105])<.1))}
    return result


def rounded(value):
    return np.round(np.asarray(value,dtype=float),6).tolist()


def compare(reference, candidate, original_q0, edited_seed_dir, candidate_digest):
    def load(path):
        files={n:(path.parent/n).read_bytes() for n in EVIDENCE_FILES}
        return load_frames(files)
    orig,oi,os_,oa,oq=load(reference)
    new,ni,ns,na,nq=load(candidate)
    require(all(orig[k]==new[k] for k in ("task","actual_seed","setting","instruction","instruction_type","scene_parameters","step_limit"))
            and orig["initial_head_rgb_sha256"]==new["initial_head_rgb_sha256"] and oq[0]["input_sha256"]==nq[0]["input_sha256"],
            "candidate and source initial scenes, instructions or policy observations do not match")
    common_queries=min(len(oq),len(nq))
    for i in range(common_queries):
        require(oq[i]["noise"]==nq[i]["noise"],f"unmatched BF16 initial flow noise in query {i}")
    for q in nq:
        require(q["noise"]["seed"]==paired.derived_seed("flow",TASK,orig["actual_seed"],q["chunk_index"]),
                "invalid candidate query seed")
    snap=candidate.parent/"observations/chunk_000.npz"
    _,q0,_=source.audit_capture.replay.load_observation(source.audit_capture.replay.Recording(snap,new,nq[0]),np)
    require(source.audit_capture.matches_commands([x["action"] for x in na[:50]],q0),"candidate Q0 differs from its issued prefix")
    original_q0=np.asarray(original_q0,dtype=np.float32)
    q0_delta=q0.astype(np.float64)-original_q0.astype(np.float64)
    archive=edited_seed_dir/"q0_actions.npz"
    with archive.with_suffix(".npz.part").open("wb") as fp:
        np.savez_compressed(fp,original=original_q0,candidate=q0,delta=q0_delta)
    archive.with_suffix(".npz.part").replace(archive)
    diff=edited_seed_dir/"paired_actions.jsonl.gz"
    partial=edited_seed_dir/"paired_actions.jsonl.gz.part"
    common=min(len(oa),len(na))
    first_change=None
    with gzip.open(partial,"wt",encoding="utf-8",compresslevel=3) as fp:
        for t,(a,b,s,z) in enumerate(zip(oa,na,os_,ns)):
            delta=np.subtract(b["action"],a["action"])
            if first_change is None and np.any(delta):
                first_change=t
            val0,val1=human_endpoint(oi,s),human_endpoint(ni,z)
            arms={}
            for side,_ in source.AXES:
                p0=fk.measured_pose(s["tcp_world"][side]);p1=fk.measured_pose(z["tcp_world"][side])
                u,v=val0[side],val1[side]
                arms[side]={"measured_tcp_delta_world_mm":rounded((p1[:3,3]-p0[:3,3])*1000),
                    "measured_tcp_angle_difference_deg":rounded(np.rad2deg(fk.rotation_error(p0[:3,:3],p1[:3,:3]))),
                    "bottle_marker_delta_world_mm":rounded((v["marker"]-u["marker"])*1000),
                    "functional0_z_original_candidate_mm":rounded([u["functional"][2]*1000,v["functional"][2]*1000]),
                    "sampled_assigned_fingers_original_candidate":[u["fingers"],v["fingers"]],
                    "measured_finger_qpos_delta_mm":rounded(v["physical_finger_qpos_mm"]-u["physical_finger_qpos_mm"]),
                    "individual_geometry_original_candidate":[u["goal"],v["goal"]]}
            row={"timestep":t,"query":t//50,"same_query_input":oq[t//50]["input_sha256"]==nq[t//50]["input_sha256"],
                 "candidate_minus_original_command":delta.tolist(),
                 "actual_joint_state_delta":np.subtract(b["actual_joint_state_after"],a["actual_joint_state_after"]).tolist(),
                 "arms":arms}
            fp.write(json.dumps(row,allow_nan=False,separators=(",",":"))+"\n")
    partial.replace(diff)
    d49 = None
    if common >= 50:
        d49 = {}
        for side,_ in source.AXES:
            values=[]
            for header,states in ((oi,os_),(ni,ns)):
                a=human_endpoint(header,states[39])[side]["marker"]
                b=human_endpoint(header,states[49])[side]["marker"]
                values.append(float(np.linalg.norm(b-a)*1000))
            d49[side]={"original":values[0],"candidate":values[1],"candidate_minus_original":values[1]-values[0]}
    result={"schema":"wsp-observed-bottle-closed-loop-pair-v1","scope":"known Development scene with an archived original and live candidate",
            "task":TASK,"actual_seed":orig["actual_seed"],"same_initial_model_input":True,
            "candidate_sha256":candidate_digest,"matched_common_noise_queries":common_queries,
            "identical_input_query_indices":[i for i in range(common_queries) if oq[i]["input_sha256"]==nq[i]["input_sha256"]],
            "original":{"official_success":orig["official_success"],"steps":orig["timesteps"],"rollout":str(reference.parent)},
            "candidate":{"official_success":new["official_success"],"steps":new["timesteps"],"rollout":str(candidate.parent)},
            "common_executed_actions":common,"first_changed_issued_action":first_change,
            "original_unpaired_tail":len(oa)-common,"candidate_unpaired_tail":len(na)-common,
            "full_q0_returned_commands":50,"common_executed_q0_tokens":min(common,50),
            "full_q0_max_abs_delta_by_coordinate":rounded(abs(q0_delta).max(axis=0)),
            "q0_command_bytes_identical":original_q0.tobytes()==q0.tobytes(),"bottle_D49_from_action39_mm":d49,
            "q0_archive":archive.name,"q0_archive_sha256":source.file_sha(archive),"candidate_q0_packet_sha256":source.file_sha(snap),
            "per_action_comparison":diff.name,"per_action_comparison_sha256":source.file_sha(diff)}
    return result


def run(args):
    dirs=source.paths(args)
    require(shutil.which("ffmpeg") is not None and args.port!=8040 and 0<args.port<65536,
            "candidate needs a separate local port and the official video encoder")
    require(args.variant!="original" and re.fullmatch(r"[a-z][a-z0-9_]+",args.variant) and
            is_sha256(args.candidate_sha256) and args.candidate_sha256!=paired.SOURCE_SHA,"invalid candidate identity")
    require(args.lane_timeout>0 and args.server_ready_timeout>=0 and len(set(args.seeds))==len(args.seeds) and args.seeds,
            "invalid trial arguments")
    root=args.output_dir.resolve()
    protected=(dirs["observed"],dirs["capture"],dirs["development"],dirs["runtime"]/"model",dirs["runtime"]/"RoboTwin",
               dirs["runtime"]/"lingbot-vla")
    require(all(not root.is_relative_to(p) and not p.is_relative_to(root) for p in protected),"trial must use a separate output root")
    materialized=verify_candidate_receipt(args.candidate_receipt,args.candidate_sha256)
    inputs=source.Inputs(dirs,args.seeds)
    cases=[inputs.get(s) for s in args.seeds]
    reference=paired.load_phase1(source.baseline.WSP/"phase1/phase1_eval.py")
    identity=paired.artifact_identity(args.variant,args.candidate_sha256)
    server={**identity,"lingbot_commit":reference.LINGBOT_REVISION,"policy_precision":"bfloat16"}
    outer=Path.cwd()
    root.mkdir(parents=True,exist_ok=True)
    results=[]
    lane_started=time.monotonic()
    with reference.run_lock(root),candidate_lane(dirs,reference,args.lane_timeout):
        print(f"Candidate lane ready after {time.monotonic()-lane_started:.3f}s",flush=True)
        if args.server_ready_timeout:
            started=time.monotonic()
            wait_for_candidate(args.port,args.server_ready_timeout)
            print(f"Candidate policy ready after {time.monotonic()-started:.3f}s after lane reservation",flush=True)
        for case in cases:
            folder=root/f"seed{case.seed}"
            folder.mkdir(exist_ok=True)
            try:
                cli=SimpleNamespace(lingbot_root=dirs["runtime"]/"lingbot-vla",robotwin_root=dirs["runtime"]/"RoboTwin",
                    tasks=[TASK],seed=case.episode["run_seed"],episodes=100,setting="demo_randomized",instruction_type="unseen",
                    checkpoint_revision=reference.CHECKPOINT_REVISION,port=args.port,host="127.0.0.1",
                    connect_timeout=120,inference_timeout=180,output_dir=folder/"candidate")
                live=reference.run_protocol(cli)
                require(all(case.protocol.get(k)==v for k,v in live.items()),"live evaluator differs from the original release")
                cli.episodes=1
                cli.output_dir.mkdir(exist_ok=True)
                protocol={**live,"arm":identity,"checkpoint":args.variant,"checkpoint_revision_expected_on_server":"sha256:"+args.candidate_sha256,
                    "episodes_per_task":1,"initial_candidate_seed":case.seed,"evaluation_purpose":"observed_weight_trial",
                    "specialty_diagnostic":SCHEMA,"source_original_episode_sha256":case.source["original_sha256"]["episode.json"],
                    "source_q0_sha256":case.source["q0_packet_sha256"],"native_audit_sha256":case.source["native_audit_sha256"],
                    "candidate_compiler":materialized,"runner_sha256":source.file_sha(Path(__file__))}
                journal=reference.Journal(cli,protocol)
                gate=first_query_gate(case,args.variant,args.candidate_sha256)
                if not journal.records[TASK]:
                    evaluator,client=reference.load_evaluator(cli)
                    factory=paired.query_hook
                    def q0_capture(ref,_save):
                        first,later=factory(ref,True),factory(ref,False)
                        return lambda env,conn,obs:(first if env.chunk_index==0 else later)(env,conn,obs)
                    with patch.object(paired,"query_hook",q0_capture):
                        one.evaluate_one(reference,evaluator,client,cli,journal,gate,server)
                one.audit_commit(reference,journal,gate,server)
                candidate,=(cli.output_dir/TASK/"rollouts").glob("*/episode.json")
                original_root=dirs["observed"] if case.episode["run_seed"]==31 else dirs["development"]
                result=compare(source.scene_file(original_root,case.seed),candidate,case.commands,folder,args.candidate_sha256)
                write_report(result,folder/"comparison.json")
                brief={"seed":case.seed,"status":"paired","original_success":result["original"]["official_success"],
                       "candidate_success":result["candidate"]["official_success"],"original_steps":result["original"]["steps"],
                       "candidate_steps":result["candidate"]["steps"],"first_changed_issued_action":result["first_changed_issued_action"],
                       "bottle_D49_from_action39_mm":result["bottle_D49_from_action39_mm"]}
            except Exception as error:
                brief={"seed":case.seed,"status":"infrastructure_or_pairing_error","error":f"{type(error).__name__}: {error}"}
                committed=list((folder/"candidate"/TASK/"rollouts").glob("*/episode.json"))
                if len(committed)==1:
                    record=read_object(committed[0])
                    brief["unpaired_committed_outcome"]={"source":str(committed[0]),"official_success":record["official_success"],
                                                         "actual_seed":record["actual_seed"],"timesteps":record["timesteps"]}
            finally:
                os.chdir(outer)
            results.append(brief)
            write_report({"schema":SCHEMA,"reference_kind":"audited original Development rollout","variant":args.variant,
                "candidate_sha256":args.candidate_sha256,"requested_seeds":args.seeds,"pairs":results},root/"trial_summary.json")
            print(json.dumps(brief,allow_nan=False),flush=True)
    return int(any(r["status"]!="paired" for r in results))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runtime-root",required=True,type=Path)
    p.add_argument("--variant",required=True)
    p.add_argument("--candidate-sha256",required=True)
    p.add_argument("--candidate-receipt",type=lambda a:Path(a).resolve())
    p.add_argument("--seeds",nargs="+",type=int,default=list(DEFAULT_SEEDS))
    p.add_argument("--port",type=int,default=8042)
    p.add_argument("--output-dir",required=True,type=Path)
    p.add_argument("--lane-timeout",type=float,default=3600.)
    p.add_argument("--server-ready-timeout",type=float,default=0.)
    for name in ("observed-root","observed-capture","observed-audit","development-root","physics-ledger","urdf"):
        p.add_argument("--"+name,type=Path)
    return run(p.parse_args())


if __name__=="__main__":
    raise SystemExit(main())
