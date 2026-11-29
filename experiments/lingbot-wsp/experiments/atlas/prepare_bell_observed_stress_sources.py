#!/usr/bin/env python3
"""Audit public Atlas inputs for the 18 previously observed Bell regression stress scenes; no inference."""

import argparse
from collections import Counter
import gzip
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import tarfile

import numpy as np

import audit_capture as audit
import inspect_failure_candidates as archives
import summarize as atlas
from paired_eval import derived_seed


SCHEMA = "wsp-bell-observed-stress-source-audit-v1"
ANALYSIS_SHA = "edf5064fe2d1fb736d14c5cbc31ada936530fee79be45b16df36495f4a62b711"
INDEX_SHA = "cb443e4f762301f1059d483ec9a2bef9874b84a909c1decfd1ee387cca0276fe"
PHASE_II_SHA = "6c171769c6a903838eab7cf0231424bfa0c99dd6c98aeffb0f4fda389fc8c8c0"
PROPOSED = "3486b93bac37a735ed809cd3632202a7318a48ff54166b11d1eaae0c6a6bbd5b"
REQUIRED = {"episode.json","input.json","atlas.json","trajectory.jsonl","physics.jsonl.gz","keyframes.npz"}
SLOT = re.compile(r"^(\d+)_seed(\d+)_([a-z0-9]+)$")
need = atlas.require


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    h=hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(2**20),b""):h.update(block)
    return h.hexdigest()


def selected_plan(path):
    data=path.read_bytes();need(sha(data)==ANALYSIS_SHA,"The published stress analysis differs")
    plan=json.loads(data)["bell_cross_task_regression"]
    cases=[(task,seed) for task,item in plan["tasks"].items() for seed in item["observed_seeds"]]
    need(len(cases)==len(set(cases))==plan["cohorts"]["observed_stress"]["pairs"]==18
         and plan["arms"]=={"original":atlas.CHECKPOINT_SHA,"proposed":PROPOSED},"Unexpected observed stress roster")
    return cases


def native_packet(raw, episode, query, issued):
    record=audit.replay.Recording(io.BytesIO(raw),episode,query)
    request, full,seed=audit.replay.load_observation(record,np)
    need(seed==query["noise"]["seed"] and request["task"]==episode["instruction"] and audit.matches_commands(list(issued),full),
         "Saved native request, prompt, flow seed or signed float32 executed prefix differs")
    return {"packet_sha256":sha(raw),"full_returned_action_shape":list(full.shape),
            "full_returned_action_f32_sha256":sha(np.ascontiguousarray(full,dtype="<f4").tobytes()),
            "executed_prefix_bytes_verified":True, "three_rgb_state_and_text_verified":True}


def measure_source(raw, ep_dir, device, parent):
    ep=json.loads(raw["episode.json"]);meta=json.loads(raw["atlas.json"]);inp=json.loads(raw["input.json"])
    task,seed=ep["task"],ep["actual_seed"];pin=SLOT.fullmatch(ep_dir.name)
    need(pin and (int(pin[1]),int(pin[2]),pin[3])==(ep["episode_index"],seed,ep["attempt_id"])
         and ep["run_seed"]==31 and ep["setting"]=="demo_randomized" and ep["instruction_type"]=="unseen"
         and type(ep["official_success"]) is bool and ep["instruction"] and all(ep[k]==meta[k] for k in atlas.EPISODE_IDENTITY),
         "Original committed episode identity differs")
    need(all(inp[k]==ep[k] for k in ("task","episode_index","run_seed","actual_seed","instruction","scene_parameters","attempt_id"))
         and sha(ep["instruction"].encode())==meta["instruction_sha256"],"Archived official instruction differs")
    need(device["variant"]=="original" and device["model_sha256"]==atlas.CHECKPOINT_SHA
         and device["lingbot_commit"]==atlas.LINGBOT_REVISION and device["policy_precision"]=="bfloat16"
         and device["gpu_uuid"] and device["pair_protocol"]=="wsp-pair-v1","Wrong attempt-specific original policy")
    telemetry=meta["telemetry"]
    need(telemetry["status"]=="complete" and telemetry["sha256"]==sha(raw["physics.jsonl.gz"]),"Original physics hash/status differs")
    timeline=[json.loads(line) for line in raw["trajectory.jsonl"].splitlines()]
    q=[r for r in timeline if r["event"]=="paired_query"]
    chunks=[r for r in timeline if r["event"]=="policy_chunk"]
    actions=[r for r in timeline if r["event"]=="executed_action"]
    n=ep["timesteps"]
    need(n>0 and len(q)==len(chunks)==ep["policy_queries"]==(n+49)//50
         and len(actions)==n==telemetry["recorded_steps"] and all(a["timestep"]==i and a["chunk_index"]==i//50
         for i,a in enumerate(actions)), "Original action or query sequence differs")
    command=np.ascontiguousarray([a["action"] for a in actions],dtype="<f4")
    need(command.shape==(n,14) and np.isfinite(command).all(),"Invalid wire actions")
    need(all(a["official_eval_success"] is False for a in actions[:-1]) and
         actions[-1]["official_eval_success"] is ep["official_success"],"Final action and official episode score disagree")
    with gzip.GzipFile(fileobj=io.BytesIO(raw["physics.jsonl.gz"])) as stream:
        initial=json.loads(next(stream))
        need(initial["event"]=="initial" and initial["state"]==telemetry["initial"],"Physics reset differs")
        count=0
        for line in stream:
            event=json.loads(line);state=event["state"]
            need(event["event"]=="executed_action" and event["timestep"]==state["action_index"]==count
                 and not state.get("missing"),"Incomplete physics timestamp")
            count+=1
        need(count==n,"Physics and policy timelines differ")
    need(q[0]["input_sha256"]["observation.images.cam_high"]==ep["initial_head_rgb_sha256"]
         and all(q[0][k]==meta["first_policy_query"][k] for k in ("input_sha256","noise")),"Initial native request differs")
    with np.load(io.BytesIO(raw["keyframes.npz"]),allow_pickle=False) as z:
        for name,query in (("head_first",q[0]),("head_last_policy_query",q[-1])):
            frame=z[name]
            need(frame.dtype==np.uint8 and frame.ndim==3 and frame.shape[-1]==3
                 and sha(frame.tobytes())==query["input_sha256"]["observation.images.cam_high"],"Saved RGB keyframe differs")
        need(int(z["last_policy_query_timestep"].item())==q[-1]["timestep"],"Last saved RGB index differs")
    queries=[]
    for k,(query,chunk) in enumerate(zip(q,chunks)):
        noise=query["noise"];start=50*k;stop=min(start+50,n)
        need(query["chunk_index"]==chunk["chunk_index"]==k and query["timestep"]==chunk["timestep"]==start
             and chunk["actions_returned"]==50 and set(query["input_sha256"])==atlas.INPUT_HASH_KEYS
             and all(atlas.is_sha256(v) for v in query["input_sha256"].values())
             and noise["seed"]==derived_seed("flow",task,seed,k) and noise["dtype"]=="torch.bfloat16"
             and noise["shape"]==[1,50,75] and atlas.is_sha256(noise["sha256"]), "Invalid original input or BF16 noise receipt")
        evidence={"chunk_index":k,"timestep":start,"executed_commands":stop-start,"input_sha256":query["input_sha256"],
                  "noise":noise,"issued_action_f32_sha256":sha(command[start:stop].tobytes()),"atlas_native_packet":None,
                  "supplemental_native_packet":None}
        packet=f"observations/chunk_{k:03d}.npz"
        if packet in raw:evidence["atlas_native_packet"]={**native_packet(raw[packet],ep,query,command[start:stop]),
                                                         "member":str(ep_dir/packet)}
        queries.append(evidence)
    captures={"episode":ep,"queries":q,"actions":command}
    header=initial["state"]
    provenance={k:sha(raw[k]) for k in sorted(REQUIRED)}
    result={"task":task,"seed":seed,"requested_seed":ep["requested_seed"],"setup_episode_index":ep["episode_index"],
            "instruction":ep["instruction"],"instruction_sha256":meta["instruction_sha256"],"instruction_type":ep["instruction_type"],
            "scene_parameters":ep["scene_parameters"],"historical_official_success":ep["official_success"],
            "historical_issued_actions":n,"historical_official_step_limit":ep["step_limit"],
            "archived_failure_mode":meta["failure_mode"],"source_archive":parent,
            "restored_run_relative":f"runs/{task}","episode_member":str(ep_dir/"episode.json"),
            "artifact_sha256":provenance, "original_server":{k:device[k] for k in ("model_sha256","lingbot_commit","pair_protocol",
                 "gpu_name","gpu_uuid","policy_precision","torch","cuda")}, "source_server_attempt_id":ep["attempt_id"],
            "initial_head_rgb_sha256":ep["initial_head_rgb_sha256"],"initial_input_sha256":q[0]["input_sha256"],
            "initial_observation_sha256":atlas.digest_json(q[0]["input_sha256"]),
            "reset_randomization_sha256":atlas.digest_json(header["scene_randomization"]),
            "initial_scene_physics_sha256":atlas.digest_json({k:header[k] for k in ("scene_rigid_entities","state")}),
            "head_keyframes_verified_at_actions":[q[0]["timestep"],q[-1]["timestep"]],
            "all_issued_actions_f32_sha256":sha(command.tobytes()),"queries":queries}
    return result,captures


def load_index(path, wanted):
    need(file_sha(path)==INDEX_SHA,"Expected the verified original Atlas 1050 recovery index")
    index=atlas.read_object(path);items=index["archive_order"]
    need(len(items)==39 and items[-1]["cumulative_episodes"]==index["coverage"]["official_scored_episodes"]==1050,
         "Wrong archive recovery chain")
    tasks={t for t,_ in wanted};servers={};matches={};found={};capture={};chain=[]
    for item in items:
        name=item["name"];need(Path(name).name==name,"Archive index includes a non-local filename")
        f=path.parent/name
        need(f.stat().st_size==item["bytes"] and file_sha(f)==item["sha256"],"Archive bytes differ from recovery index")
        manifest=None;protocols={};buckets={}
        with tarfile.open(f,"r|*") as stream:
            for m in stream:
                if not m.isfile():continue
                p=PurePosixPath(m.name);k=p.parts
                if m.name=="snapshot_manifest.json":
                    manifest=json.load(stream.extractfile(m))
                    need(manifest["schema"]=="lingbot-atlas-archive-v1" and len(manifest["includes"])==item["new_episodes"]
                         and len(manifest["committed"])==item["cumulative_episodes"],"Increment count differs")
                    for slot,receipt in manifest["committed"].items():
                        task=slot.split("/")[0];key=task,receipt["actual_seed"]
                        if key in wanted:
                            need(key not in matches or matches[key]==(slot,receipt),"Conflicting cumulative source identity")
                            matches[key]=(slot,receipt)
                    continue
                if len(k)<3 or k[0]!="runs" or k[1] not in tasks:continue
                task=k[1]
                if len(k)==3 and k[2]=="run.json":
                    run=json.load(stream.extractfile(m));archives.check_protocol(run,task,True)
                    need(run["protocol"]["tasks"]==[task],"Original task protocol differs")
                    protocols[task]=atlas.digest_json(run["protocol"]);continue
                if len(k)==3 and k[2]=="stages.jsonl":
                    for line in stream.extractfile(m):
                        stage=json.loads(line)
                        if stage["event"]=="policy_connected" and stage["task"]==task:
                            who=(task,stage["attempt_id"]);meta=stage["metadata"]
                            need(who not in servers or servers[who]==meta,"Attempt-specific server receipt changed")
                            servers[who]=meta
                    continue
                if len(k) not in (6,7) or k[2:4]!=(task,"rollouts"):continue
                slot=SLOT.fullmatch(k[4])
                if not slot:continue
                key=(task,int(slot[2]));member="/".join(k[5:])
                if key in wanted and (member in REQUIRED or re.fullmatch(r"observations/chunk_\d+\.npz",member)):
                    row=buckets.setdefault(key,({},PurePosixPath(*k[:5])))
                    need(member not in row[0],"Repeated source member")
                    row[0][member]=stream.extractfile(m).read()
        need(manifest is not None,"Missing cumulative archive manifest")
        for key,(raw,folder) in buckets.items():
            need(REQUIRED<=raw.keys() and key in matches and key[0] in protocols,"Incomplete archived stress episode")
            ep=json.loads(raw["episode.json"]);slot,receipt=matches[key]
            need(slot in manifest["includes"] and slot==f"{key[0]}/{ep['episode_index']:03d}"
                 and receipt["path"]==str(folder/"episode.json") and receipt["sha256"]==sha(raw["episode.json"])
                 and receipt["official_success"] is ep["official_success"],"Native episode does not match committed Atlas slot")
            row,pack=measure_source(raw,folder,servers[(key[0],ep["attempt_id"])],name)
            row["source_protocol_sha256"]=protocols[key[0]]
            if key in found:
                need(found[key]["artifact_sha256"]==row["artifact_sha256"],"Different payload for duplicate stress case")
            else:found[key],capture[key]=row,pack
        chain.append({"name":name,"sha256":item["sha256"],"selected_payloads":len(buckets)})
    need(set(wanted)==set(found)==set(matches),"Some registered public episodes were not recovered")
    return found,capture,chain


def phase_two(path, rows, native):
    need(file_sha(path)==PHASE_II_SHA,"Unrecognized public previously matched capture")
    packets={};replays={};audit_report=None
    with tarfile.open(path,"r|*") as stream:
        for member in stream:
            if not member.isfile():continue
            k=PurePosixPath(member.name).parts
            if member.name=="exact_capture_audit.json":
                audit_report=json.load(stream.extractfile(member));continue
            if len(k) not in (5,6) or k[0]!=k[1] or k[2]!="rollouts":continue
            slot=SLOT.fullmatch(k[3])
            if not slot:continue
            key=k[0],int(slot[2])
            if key not in rows:continue
            if len(k)==5 and k[4]=="episode.json":replays[key]=json.load(stream.extractfile(member))
            if len(k)==6 and k[4]=="observations" and re.fullmatch(r"chunk_\d+\.npz",k[5]):
                which=key,int(k[5][6:-4]);need(which not in packets,"Repeated old native packet")
                packets[which]=(member.name,stream.extractfile(member).read())
    need(audit_report and audit_report["base_sha256"]==atlas.CHECKPOINT_SHA,"Incorrect replay audit")
    refs={(e["task"],e["actual_seed"],q["chunk_index"]):q for e in audit_report["episodes"] if e["episode_metadata_matched"]
          for q in e["queries"] if q["exact"] and q["input_and_noise_matched"] and q["executed_commands_matched"]}
    for (key,k),(name,data) in packets.items():
        origin=native[key];ep=origin["episode"];old=replays[key];query=origin["queries"][k];item=rows[key]["queries"][k]
        need(all(old[f]==ep[f] for f in audit.EPISODE_FIELDS) and (*key,k) in refs,"Old scene/instruction/outcome differs")
        q=refs[(*key,k)];start=query["timestep"];issued=origin["actions"][start:start+50]
        need(q["snapshot_sha256"]==sha(data) and q["noise_sha256"]==query["noise"]["sha256"] and q["input_sha256"]==query["input_sha256"]
             and q["timestep"]==start and q["executed_commands"]==len(issued),"Old packet hash, clock or noise differs")
        item["supplemental_native_packet"]={**native_packet(data,ep,query,issued),"archive":path.name,"member":name}
    return {"archive":path.name,"sha256":PHASE_II_SHA,"matched_native_packets":len(packets),
            "distinct_observed_cases":len({key for key,_ in packets})}


def build(args):
    roster=selected_plan(args.analysis)
    found,native,chain=load_index(args.index,set(roster))
    other=phase_two(args.matched_packets,found,native) if args.matched_packets else None
    by_task={}
    for task in dict.fromkeys(t for t,_ in roster):
        group=[found[k] for k in roster if k[0]==task]
        by_task[task]={"observed_scenes":len(group),"historical_official_successes":sum(r["historical_official_success"] for r in group),
                       "actual_original_gpu_counts":dict(Counter(r["original_server"]["gpu_name"] for r in group)),
                       "queries":sum(len(r["queries"]) for r in group)}
    queries=[q for k in roster for q in found[k]["queries"]]
    has_packet=lambda q:q["atlas_native_packet"] is not None or q["supplemental_native_packet"] is not None
    return {"schema":SCHEMA,"source_only":True,"scope":"Previously observed, outcome-selected run31 stress roster; separate from independent randomized32. This CPU audit creates zero official scores.",
            "analysis_sha256":ANALYSIS_SHA,"source_index_sha256":INDEX_SHA,"source_archive_count":len(chain),
            "source_archives":chain,"source_atlas_official_episodes":1050,"original_checkpoint_sha256":atlas.CHECKPOINT_SHA,
            "proposed_checkpoint_sha256":PROPOSED,"by_task":by_task,"per_episode":[found[k] for k in roster],
            "supplement_audit":other,"total_queries":len(queries),"atlas_native_packets":sum(q["atlas_native_packet"] is not None for q in queries),
            "supplemental_native_packets":sum(q["supplemental_native_packet"] is not None for q in queries),
            "queries_without_native_packet_in_checked_archives":sum(not has_packet(q) for q in queries),
            "scenes_without_native_packet_in_checked_archives":sum(not any(has_packet(q) for q in found[k]["queries"]) for k in roster),
            "fully_executed_chunks_with_all_50_wire_commands":sum(q["executed_commands"]==50 for q in queries),
            "partially_executed_tails":sum(q["executed_commands"]<50 for q in queries),
            "limits":["Per-query initial noise is a recorded SHA-256 of the [1,50,75] torch.bfloat16 tensor plus its derived seed; the 1050 archive does not supply its tensor bytes.",
                      "head_first and head_last_policy_query are original pixels. Other RGB and native 14-coordinate states are fingerprints unless a verified native packet is listed.",
                      "Source success and failure are historical official scores, not fresh same-device references or treatment comparisons.",
                      "The 18 known stress cases were chosen before this audit, do not expand either the independent randomized32 or its statistical denominators."],
            "execution_handoff":{"archival_root":"Restore original increment chain with restore_baseline.py; each restored_run_relative locates its task root.",
                "alarmclock":"recapture_alarmclock_observed_q1.py --source-run <restored>/runs/click_alarmclock --panel closed-precontact --source-only --urdf <pinned-URDF> verifies these six. --capture --runtime-root <runtime> --output <new-directory> collects fresh originals without requiring the historical outcome on its pinned L4 UUID.",
                "remaining_tasks":"For the other 12 use a thin task-generic original recorder around run_locked_scene.evaluate_one, OriginalInputCapture and capture_first_two, using the source setup index and archived official instruction. The existing capture_original_query_prefix.capture_case can enforce an expected score or stop at one query and is not an unrestricted fresh full-episode scorer.",
                "candidate":"Reuse run_locked_scene.evaluate_one and replay_original_instruction with the new L4 original's input gate, actual GPU UUID, frozen model SHA and shared BF16 noise hashes. Keep new L4 outcomes even if they differ from history; log historical vs fresh original separately. No candidate or new baseline was executed here."}}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index",type=Path,required=True)
    p.add_argument("--analysis",type=Path,default=Path(__file__).with_name("bell_cross_task_regression_analysis.json"))
    p.add_argument("--matched-packets",type=Path,help="Optional published lingbot_phaseII_original_matched_evidence.tgz")
    p.add_argument("--json",type=Path,help="Write the full observed source receipt; default prints it to stdout")
    args=p.parse_args()
    report=build(args)
    atlas.write_report(report,args.json)
    if args.json:
        print(json.dumps({"verified":len(report["per_episode"]),"queries":report["total_queries"],
                          "source_index_sha256":INDEX_SHA,"receipt_sha256":file_sha(args.json)},sort_keys=True))


if __name__=="__main__":
    main()
