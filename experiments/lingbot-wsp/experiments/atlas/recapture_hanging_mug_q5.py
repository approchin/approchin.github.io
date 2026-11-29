#!/usr/bin/env python3
"""Audit or recapture original Q5 on five previously observed mug scenes; no changes to policy weights."""

import argparse
import gzip
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import sys
import tarfile
import tempfile

import numpy as np

import audit_capture as audit
import capture_original_query_prefix as prefix
import derive_hanging_mug_release_phases as phases
import measure_hanging_mug_contact_transfer as transfer
from prepare_bell_observed_stress_sources import INDEX_SHA, REQUIRED, file_sha, measure_source
from summarize import digest_json, read_object, require, write_report


TASK = "hanging_mug"
CHUNK = 5
SCHEMA = "wsp-observed-mug-q5-recapture-v1"
GROUPS = {"a100-cross":(3200024,3200030,3200007), "l4-fidelity":(3200064,3200060)}
CASES = {
    3200024:("lateral_miss","039_mug/base7",False,"6ffd7b9ab8069e9bc7c1a2de92a8f6436676d1435498eee61c2b41e1334234ba"),
    3200030:("same_asset_normal","039_mug/base7",True,"73ac5f5fe7346b7d7af8ca198c53dfda631a52ab56488e340c9598b6efa89518"),
    3200007:("delayed_height_control","039_mug/base1",True,"7dcbe6adad5922d74f68f36f5f48ea490e2fb919c832819b4569fc993b30e61b"),
    3200064:("independent_lateral_miss","039_mug/base8",False,"8993fe7a041e9420cf6778a497f99a2c707bf137551cec12ff933f1d204295f4"),
    3200060:("l4_normal_control","039_mug/base1",True,"092e9f4f2801914e56eb9c5b3ed740f9dabe07352bce0e65c8325d4af4bdef71"),
}


def physical(raw, seed, success, archive_name):
    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as stream:
        header=json.loads(next(stream))["state"]
        states=[json.loads(line)["state"] for line in stream]
    require(len(states)>=300,"The archived Q5 chunk did not execute through action 299")
    stage=phases.stages(header,states,seed)
    motion=transfer.measure(header,states,{**stage,"seed":seed,"official_success":success,"archive":archive_name})
    return {"at_q5_input_after_249":stage["samples"]["before_q5"],
            "at_last_q5_action_299":stage["samples"]["before_q6"],"first_rack_contact_after_airborne":stage["first_rack_contact_after_airborne"],
            "right_opening_begins":stage["right_opening_begins"],"first_fully_open":stage["samples"]["first_full_open"],
            "first_joint_scoring_condition_sample":stage["first_joint_official_condition_sample"],
            "eligible_for_x_only_at_299":motion["eligible_for_x_only_at_action"],
            "signed_x_distance_to_boundary_mm":motion["signed_x_distance_to_boundary_mm"]}


def source_evidence(index, archive_root):
    require(file_sha(index)==INDEX_SHA,"Expected the official Atlas 1050 public index")
    entries={r["name"]:r for r in read_object(index)["archive_order"]}
    final_receipts=None;found={};archives=[]
    for name in phases.INCREMENTS:
        item=entries[name];path=archive_root/name
        require(path.stat().st_size==item["bytes"] and file_sha(path)==item["sha256"],"Public archive differs from index")
        buffers={};devices={};run=None
        with tarfile.open(path,"r|*") as z:
            first=z.next()
            require(first.name=="snapshot_manifest.json","Missing archived manifest")
            manifest=json.load(z.extractfile(first))
            if name==phases.INCREMENTS[-1]:
                require(digest_json(manifest)==phases.ATLAS_HEAD and len(manifest["committed"])==1050,"Wrong Atlas head")
                final_receipts=manifest["committed"]
            slots={PurePosixPath(v["path"]).parent:(k,v) for k,v in manifest["committed"].items()
                   if k in manifest["includes"] and k.startswith(TASK+"/") and v["actual_seed"] in CASES}
            for member in z:
                if not member.isfile():continue
                p=PurePosixPath(member.name)
                if member.name==f"runs/{TASK}/run.json":
                    run=json.load(z.extractfile(member));phases.archive.check_protocol(run,TASK,True)
                elif member.name==f"runs/{TASK}/stages.jsonl":
                    for stage in map(json.loads,z.extractfile(member)):
                        if stage["event"]=="policy_connected" and stage["task"]==TASK:
                            key=stage["attempt_id"]
                            require(key not in devices or devices[key]==stage["metadata"],"Conflicting original service")
                            devices[key]=stage["metadata"]
                elif p.parent in slots and p.name in REQUIRED:
                    raw=buffers.setdefault(p.parent,{})
                    require(p.name not in raw,"Repeated native artifact")
                    raw[p.name]=z.extractfile(member).read()
                elif p.parent.parent in slots and p.parent.name=="observations" and p.name.endswith(".npz"):
                    buffers.setdefault(p.parent.parent,{})[f"observations/{p.name}"]=z.extractfile(member).read()
        require(run and set(slots)==set(buffers),"Incomplete public increment")
        archives.append({"name":name,"bytes":item["bytes"],"sha256":item["sha256"]})
        for folder,raw in buffers.items():
            slot,receipt=slots[folder];ep=json.loads(raw["episode.json"]);seed=ep["actual_seed"]
            role,asset,old_score,ep_sha=CASES[seed]
            require(seed not in found and REQUIRED<=raw.keys() and ep_sha==receipt["sha256"]==hashlib.sha256(raw["episode.json"]).hexdigest()
                    and ep["scene_parameters"]=={"{A}":asset,"{B}":"040_rack/base0"} and receipt["official_success"] is ep["official_success"] is old_score,
                    "Wrong mug asset, archived score, or original episode")
            row,_=measure_source(raw,folder,devices[ep["attempt_id"]],name)
            q5,q6=row["queries"][5:7]
            require(q5["timestep"]==250 and q5["executed_commands"]==50 and q6["timestep"]==300,"Incomplete Q5/Q6 timeline")
            group=next(g for g,seeds in GROUPS.items() if seed in seeds)
            require(row["original_server"]["gpu_name"]==("NVIDIA L4" if group=="l4-fidelity" else "NVIDIA A100-SXM4-40GB"),
                    "Archived GPU group differs")
            found[seed]={"seed":seed,"role":role,"group":group,"slot":slot,"archive":name,"archive_member":str(folder/"episode.json"),
                         "artifact_sha256":row["artifact_sha256"],"original_server":row["original_server"],
                         "instruction":ep["instruction"],"instruction_sha256":row["instruction_sha256"],"setup_episode_index":ep["episode_index"],
                         "scene_parameters":ep["scene_parameters"],"historical_official_success":old_score,"historical_steps":ep["timesteps"],
                         "source_protocol_sha256":digest_json(run["protocol"]),"q0_input_sha256":row["initial_input_sha256"],
                         "q5":q5,"q6":q6,"source_phase":physical(raw["physics.jsonl.gz"],seed,old_score,name)}
    require(set(found)==set(CASES) and final_receipts and all(final_receipts[e["slot"]]["sha256"]==e["artifact_sha256"]["episode.json"]
            for e in found.values()),"The complete five-case source cohort differs")
    require(found[3200024]["source_phase"]["eligible_for_x_only_at_299"] and found[3200064]["source_phase"]["eligible_for_x_only_at_299"]
            and found[3200060]["source_phase"]["eligible_for_x_only_at_299"]
            and found[3200007]["source_phase"]["first_fully_open"]["failed_components"]==["z"],
            "Archived lateral anchors or delayed-Z control no longer match the registered observation")
    result={"schema":SCHEMA,"task":TASK,"source_index_sha256":INDEX_SHA,"original_model_sha256":prefix.trial.paired.SOURCE_SHA,
            "source_archives":archives,"query":5,"source_phase_scope":"Q5 is generated from the input after action 249. Its 50 commands span 250..299. Q6 starts from the sample after 299.",
            "cases":[found[s] for seeds in GROUPS.values() for s in seeds],"new_policy_queries":0,"new_official_scores":0}
    result["content_sha256"]=digest_json(result)
    return result


def runtime_source(source_run, row):
    ep_path,ep=audit.episodes(source_run,TASK)[row["seed"]]
    require(all(file_sha(ep_path.parent/name)==digest for name,digest in row["artifact_sha256"].items()),
            "Restored original episode, timeline, image evidence, or physics differs")
    run=read_object(source_run/"run.json")
    phases.archive.check_protocol(run,TASK,True)
    require(digest_json(run["protocol"])==row["source_protocol_sha256"],"Restored protocol differs")
    with (source_run/"stages.jsonl").open(encoding="utf-8") as f:
        servers=[s["metadata"] for s in map(json.loads,f) if s.get("event")=="policy_connected"
                 and s["task"]==TASK and s["attempt_id"]==ep["attempt_id"]]
    require(servers and all(s==servers[0] for s in servers)
            and all(servers[0].get(k)==v for k,v in row["original_server"].items()),"Wrong historical per-attempt GPU or checkpoint")
    return ep_path,ep,servers[0]


def capture(args):
    proof=read_object(args.source_receipt)
    require(proof["schema"]==SCHEMA and proof["source_index_sha256"]==INDEX_SHA
            and proof["original_model_sha256"]==prefix.trial.paired.SOURCE_SHA and
            proof["content_sha256"]==digest_json({k:v for k,v in proof.items() if k!="content_sha256"}),"Different source receipt")
    rows={r["seed"]:r for r in proof["cases"]}
    require(set(rows)==set(CASES) and all(rows[s]["artifact_sha256"]["episode.json"]==CASES[s][3] for s in CASES),"Wrong source cohort")
    seeds=[s for g,ss in GROUPS.items() if args.group in ("all",g) for s in ss]
    sources={s:runtime_source(args.source_run,rows[s]) for s in seeds}
    runtime=args.runtime_root
    sys.path.insert(0,str(runtime/"lingbot-vla"))
    from deploy.websocket_client_policy import WebsocketClientPolicy
    client=WebsocketClientPolicy(host="127.0.0.1",port=args.port)
    try:server=client.get_server_metadata()
    finally:
        if callable(getattr(client,"close",None)):client.close()
        elif hasattr(client,"_ws"):client._ws.close()
    require(server["gpu_name"]=="NVIDIA L4" and server["gpu_uuid"] and server["policy_precision"]=="bfloat16"
            and server["model_sha256"]==prefix.trial.paired.SOURCE_SHA and server["variant"]=="original"
            and server["lingbot_commit"]==phases.archive.atlas.LINGBOT_REVISION,"Expected the pinned original service on an L4")
    reference=prefix.trial.paired.load_phase1(prefix.trial.locked.WSP/"phase1/phase1_eval.py")
    output=args.output
    for protected in (args.source_run, runtime/"model", runtime/"RoboTwin", runtime/"lingbot-vla"):
        require(not output.is_relative_to(protected) and not protected.is_relative_to(output),"Keep replay output away from inputs")
    output.mkdir(parents=True,exist_ok=False)
    origin=Path.cwd();results=[];native_records=[]
    for seed in seeds:
        r=rows[seed];ep_path,ep,original_server=sources[seed]
        normalize_uuid=lambda v:str(v).removeprefix("GPU-").lower()
        exact=normalize_uuid(server["gpu_uuid"])==normalize_uuid(original_server["gpu_uuid"])
        expected="same_gpu_exact_prefix" if exact else "fresh_L4_cross_device"
        path=output/f"{TASK}_{seed}_q5"
        item={"seed":seed,"source_group":r["group"],"role":r["role"],"comparison":expected,
              "source_gpu_uuid":original_server["gpu_uuid"],"capture_gpu_uuid":server["gpu_uuid"],
              "historical_official_success":ep["official_success"],"fresh_official_success":None}
        try:
            # A resumed Atlas task's run-level server-source.json may belong to its first A100 visit.
            # Expose the verified attempt-specific metadata to the existing prefix reader.
            with tempfile.TemporaryDirectory(prefix="mug-observed-source-") as temp:
                view=Path(temp).resolve();(view/TASK/"rollouts").mkdir(parents=True)
                (view/TASK/"rollouts"/ep_path.parent.name).symlink_to(ep_path.parent,target_is_directory=True)
                (view/"run.json").symlink_to(args.source_run/"run.json")
                per_attempt_server=dict(original_server)
                if exact:per_attempt_server["gpu_uuid"]=server["gpu_uuid"]
                write_report(per_attempt_server,view/"server-source.json")
                choice={"task":TASK,"seed":seed,"chunk":CHUNK,"role":r["role"],"source_run":str(view),
                        "match_archived_input":exact,"replay_archived_instruction":True}
                saved=prefix.capture_case(runtime,choice,path,args.port,reference)
            query=saved["query"]
            require(saved["source_episode_sha256"]==r["artifact_sha256"]["episode.json"] and
                    saved["original_server"]["gpu_uuid"]==server["gpu_uuid"] and saved["episode"]["instruction"]==r["instruction"]
                    and query["timestep"]==250 and saved["scored_on_capture_runtime"] is False,"Wrong restored original or native Q5")
            packet=path/saved["packet"]
            require(file_sha(packet)==saved["packet_sha256"],"Saved Q5 packet digest differs")
            _,actions,_=audit.replay.load_observation(audit.replay.Recording(packet,saved["episode"],query),np)
            ah=hashlib.sha256(np.ascontiguousarray(actions,dtype="<f4").tobytes()).hexdigest()
            copied={k:query["input_sha256"][k]==r["q5"]["input_sha256"][k] for k in query["input_sha256"]}
            same_noise=query["noise"]==r["q5"]["noise"]
            same_actions=ah==r["q5"]["issued_action_f32_sha256"]
            if exact:
                require(saved["matching_archived_queries"]==list(range(6)) and all(copied.values()) and same_noise and same_actions,
                        "Same-device Q0..Q5 and 50-action Q5 reply did not reproduce")
            gates=list((path/"prefix"/TASK/"rollouts").glob("*/first-query-gate.json"))
            require(len(gates)==1,"Missing fresh Q0 first-query gate")
            first_gate=read_object(gates[0])
            require(first_gate["instruction_sha256"]==r["instruction_sha256"] and first_gate["actual_seed"]==seed,
                    "Fresh Q0 instruction or setup identity differs")
            item.update(status="native_q5_captured",packet=str(packet.relative_to(output)),packet_sha256=saved["packet_sha256"],
                        raw_receipt=str((path/"receipt.json").relative_to(output)),fresh_q5_noise=query["noise"],
                        fresh_q0_inputs=first_gate["initial_input_sha256"],same_q0_inputs=first_gate["initial_input_sha256"]==r["q0_input_sha256"],
                        fresh_q5_inputs=query["input_sha256"],exact_q5_input_fields=copied,same_q5_noise=same_noise,
                        fresh_returned_action_f32_sha256=ah,same_q5_commands=same_actions,
                        fresh_executed_q5_actions=0,fresh_action299_measured=False)
        except Exception as err:
            completed=audit.episodes(path/"prefix",TASK)
            if seed in completed and completed[seed][1]["timesteps"]<=250 and str(err)=="Original episode finished before the requested Q5":
                finished_path,finished=completed[seed]
                device=read_object(path/"prefix"/"server-source.json")
                require(all(device.get(k)==server[k] for k in ("gpu_uuid","variant","model_sha256","lingbot_commit","policy_precision"))
                        and finished["instruction"]==r["instruction"] and finished["scene_parameters"]==r["scene_parameters"],
                        "Early original ending changed the official scene")
                item.update(status="official_episode_ended_before_q5",fresh_official_success=finished["official_success"],
                            fresh_endpoint_steps=finished["timesteps"],fresh_episode_sha256=file_sha(finished_path),
                            fresh_executed_q5_actions=0,fresh_action299_measured=False)
            else:item.update(status="capture_or_fidelity_error",error=f"{type(err).__name__}: {err}")
        finally:os.chdir(origin)
        results.append(item)
        record={"task":TASK,"seed":seed,"chunk":CHUNK,"role":r["role"],"status":item["status"]}
        if item["status"]=="native_q5_captured":
            record.update(status="captured",receipt=item["raw_receipt"],matching_archived_queries=saved["matching_archived_queries"])
        native_records.append(record)
        write_report({"schema":prefix.SCHEMA,"scope":"Observed original Q5 packets. Per-packet source episode labels are historical; fresh outcomes are in mug_q5_capture.json.",
                      "records":native_records},output/"capture_summary.json")
        write_report({"schema":SCHEMA,"source_receipt_sha256":file_sha(args.source_receipt),"requested":seeds,
                      "scope":"Native Q5 acquisition from the official original. A captured Q5 stops before its first command is applied. Any real early termination is reported separately.",
                      "results":results,"complete":len(results)==len(seeds) and not any(x["status"]=="capture_or_fidelity_error" for x in results)},
                     output/"mug_q5_capture.json")
        print(json.dumps({"seed":seed,"comparison":expected,"status":item["status"]}),flush=True)
    return int(any(x["status"]=="capture_or_fidelity_error" for x in results))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    op=p.add_mutually_exclusive_group(required=True);op.add_argument("--source-only",action="store_true");op.add_argument("--capture",action="store_true")
    for key in ("index","archive-root","source-run","source-receipt","runtime-root","output"):p.add_argument("--"+key,type=Path)
    p.add_argument("--group",choices=("all",*GROUPS),default="all");p.add_argument("--port",type=int,default=8040)
    args=p.parse_args()
    if args.source_only:
        if not args.index:p.error("Supply the verified public Atlas 1050 --index")
        result=source_evidence(args.index,args.archive_root or args.index.parent)
        write_report(result,args.output)
        if args.output:print(json.dumps({"verified":len(result["cases"]),"source_file_sha256":file_sha(args.output)}))
        return 0
    if not (args.source_run and args.source_receipt and args.runtime_root and args.output and 0<args.port<65536):
        p.error("Capture requires the source receipt, restored task root, official runtime, new output directory and service port")
    for key in ("source_run","source_receipt","runtime_root","output"):setattr(args,key,getattr(args,key).resolve())
    return capture(args)


if __name__=="__main__":
    raise SystemExit(main())
