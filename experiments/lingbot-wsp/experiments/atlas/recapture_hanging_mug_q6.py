#!/usr/bin/env python3
"""Recapture Q5 and Q6 in the same two original prefixes through actions 300–301."""

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import tarfile
from tempfile import TemporaryDirectory

import numpy as np

import recapture_hanging_mug_q5 as q5
from summarize import digest_json, read_object, require, write_report


SCHEMA = "wsp-observed-mug-q6-recapture-v1"
OBSERVABILITY_SHA = "bb9af1166902b05257f5315730f2092f9f0729641169298e3ad482ea5c96ccd3"
PUBLIC_L4_SHA = "cea030073020fc3e7101e9b665c72845cc461e1806a60709835e646a844c3cb8"
SEEDS = q5.GROUPS["l4-fidelity"]
TASK, CHUNK, START = q5.TASK, 6, 300
STEPS = (300, 301)
GRIP_AT_INPUT = 0.10154228657484055


def numeric_sha(rows, dtype="<f4"):
    return hashlib.sha256(np.ascontiguousarray(rows, dtype=dtype).tobytes()).hexdigest()


def gpu_uuid(value):
    return str(value).lower().removeprefix("gpu-")


def source_q6(root, row, observed):
    archive = root / row["archive"]
    folder = Path(row["archive_member"]).parent
    with tarfile.open(archive, "r:gz") as bundle:
        raw = {name: bundle.extractfile(str(folder/name)).read()
               for name in ("trajectory.jsonl", "physics.jsonl.gz")}
    require(all(hashlib.sha256(data).hexdigest() == row["artifact_sha256"][name] for name,data in raw.items())
            and observed["artifact_sha256"] == row["artifact_sha256"], "Q6 archive identity differs")
    wire = [json.loads(line) for line in raw["trajectory.jsonl"].splitlines()]
    actions = {r["timestep"]: r for r in wire if r["event"] == "executed_action"}
    state, = (r["state"] for r in wire if r["event"] == "policy_chunk" and r["timestep"] == START)
    samples = {r["timestep"]: r["state"] for r in map(json.loads,gzip.decompress(raw["physics.jsonl.gz"]).splitlines())
               if r["event"] == "executed_action" and r["timestep"] in (299,*STEPS)}
    oracle = observed["queries"][CHUNK]
    query = row["q6"]
    require(len(state) == 14 and state[13] == GRIP_AT_INPUT and state == actions[299]["state_after"]
            and numeric_sha(state,"<f8") == oracle["state_sha256"] == query["input_sha256"]["observation.state"]
            and oracle["input_sha256"] == query["input_sha256"] and oracle["noise"] == query["noise"]
            and oracle["issued_action_f32_sha256"] == query["issued_action_f32_sha256"]
            and oracle["wire_commands_available"] == query["executed_commands"] in (10,50)
            and oracle["full_native_packet"] is False and not query["atlas_native_packet"]
            and row["source_phase"]["right_opening_begins"] == 301,
            "Archived Q6 state, observation or release anchor differs")
    require(set(samples) == {299,*STEPS} and all(i == s["action_index"] and not s.get("missing") for i,s in samples.items()),
            "Archived Q6 action-end samples are incomplete")
    return {"gripper_input":state[13], "input_state":state, "input_state_sha256":oracle["state_sha256"],
            "before":samples[299], "actions":[{"trace":actions[i],"physics":samples[i]} for i in STEPS],
            "first_two_issued_f32_sha256":numeric_sha([actions[i]["action"] for i in STEPS]),
            "exact_head_keyframe":oracle["exact_head_keyframe"]}


def source_only(args):
    require(q5.file_sha(args.observability) == OBSERVABILITY_SHA
            and q5.file_sha(args.public_l4_receipt) == PUBLIC_L4_SHA, "The public observability or device receipt differs")
    observed = {r["seed"]:r for r in read_object(args.observability)["episodes"]}
    device = read_object(args.public_l4_receipt)["archival_gpu_uuid"]
    old = q5.source_evidence(args.index, args.archive_root or args.index.parent)
    rows = {r["seed"]:r for r in old["cases"]}
    selected = []
    for seed in SEEDS:
        row = rows[seed]
        require(gpu_uuid(device) == gpu_uuid(row["original_server"]["gpu_uuid"]) == gpu_uuid(observed[seed]["gpu_uuid"]),
                "The published L4 receipts disagree")
        selected.append({**row,"historical_q6_window":source_q6(args.archive_root or args.index.parent,row,observed[seed])})
    result = {"schema":SCHEMA,"task":TASK,"query":CHUNK,"scope":"Historical original evidence verified on CPU",
              "source_index_sha256":q5.INDEX_SHA,"observability_sha256":OBSERVABILITY_SHA,
              "public_l4_receipt_sha256":PUBLIC_L4_SHA,"public_l4_gpu_uuid":device,
              "fresh_policy_queries":0,"fresh_executed_actions":0,"cases":selected}
    return {**result,"content_sha256":digest_json(result)}


def capture_case(args, row, original, server, reference, folder):
    prefix = q5.prefix
    ep_path, episode, archival_server = original
    with TemporaryDirectory(prefix="mug-q6-original-") as temporary:
        view = Path(temporary).resolve()
        (view/TASK/"rollouts").mkdir(parents=True)
        (view/TASK/"rollouts"/ep_path.parent.name).symlink_to(ep_path.parent,target_is_directory=True)
        (view/"run.json").symlink_to(args.source_run/"run.json")
        write_report({**archival_server,"gpu_uuid":server["gpu_uuid"]},view/"server-source.json")
        chosen = {"task":TASK,"seed":row["seed"],"chunk":CHUNK,"role":row["role"],"source_run":str(view),
                  "match_archived_input":True,"replay_archived_instruction":True,"execute_query_prefix":len(STEPS),
                  "capture_prior_queries":[CHUNK-1]}
        raw = prefix.capture_case(args.runtime_root,chosen,folder,args.port,reference)
    query = raw["query"]
    historical = row["q6"]
    packet = folder/raw["packet"]
    require(raw["source_episode_sha256"] == row["artifact_sha256"]["episode.json"]
            and raw["original_server"]["gpu_uuid"] == server["gpu_uuid"]
            and raw["episode"]["instruction"] == episode["instruction"] and not raw["scored_on_capture_runtime"]
            and raw["matching_archived_queries"] == list(range(CHUNK+1))
            and query["timestep"] == START and query["noise"] == historical["noise"]
            and query["input_sha256"] == historical["input_sha256"]
            and q5.file_sha(packet) == raw["packet_sha256"], "Q6 native replay or source provenance differs")
    replay = q5.audit.replay
    _, returns, _ = replay.load_observation(replay.Recording(packet,raw["episode"],query),np)
    earlier, = raw["prior_query_captures"]
    q5_query = earlier["query"]
    q5_packet = folder/earlier["packet"]
    q5_history = row["q5"]
    require(earlier["source_episode_sha256"] == raw["source_episode_sha256"]
            and earlier["episode"] == raw["episode"] and earlier["original_server"] == raw["original_server"]
            and not earlier["scored_on_capture_runtime"] and earlier["matching_archived_queries"] == list(range(CHUNK))
            and q5_query["chunk_index"] == CHUNK-1 and q5_query["timestep"] == START-50
            and q5_query["input_sha256"] == q5_history["input_sha256"] and q5_query["noise"] == q5_history["noise"]
            and q5.file_sha(q5_packet) == earlier["packet_sha256"],"Q5 packet failed same-prefix provenance checks")
    _, q5_returns, _ = replay.load_observation(replay.Recording(q5_packet,raw["episode"],q5_query),np)
    require(q5_history["executed_commands"] == len(q5_returns) == 50
            and numeric_sha(q5_returns) == q5_history["issued_action_f32_sha256"], "Q5 original output differs")
    q5_receipt = folder/"receipt_q5.json"
    write_report(earlier,q5_receipt)
    actual = raw["executed_query_prefix"]
    motions = actual["actions"]
    issued = np.asarray([r["trace"]["action"] for r in motions],dtype="<f4")
    require(tuple(r["trace"]["timestep"] for r in motions) == STEPS
            and actual["before"]["action_index"] == START-1
            and q5.audit.matches_commands(issued.tolist(),returns)
            and numeric_sha(issued) == row["historical_q6_window"]["first_two_issued_f32_sha256"]
            and numeric_sha(returns[:historical["executed_commands"]]) == historical["issued_action_f32_sha256"],
            "Q6 return/issued action evidence differs")
    return {"seed":row["seed"],"status":"captured","historical_official_success":episode["official_success"],
            "fresh_official_success":None,"packet":str(packet.relative_to(args.output)),"packet_sha256":raw["packet_sha256"],
            "receipt":str((folder/"receipt.json").relative_to(args.output)),"original_server":raw["original_server"],
            "source_episode_sha256":raw["source_episode_sha256"],"matching_archived_queries":raw["matching_archived_queries"],
            "fresh_input_sha256":query["input_sha256"],"fresh_noise":query["noise"],"fresh_returned_50_f32_sha256":numeric_sha(returns),
            "archived_q6_matched_command_count":historical["executed_commands"],"fresh_executed_action_indices":list(STEPS),
            "fresh_executed_2_f32_sha256":numeric_sha(issued),"fresh_physics_window":actual,
            "q5_from_same_official_prefix":{"packet":str(q5_packet.relative_to(args.output)),
                "receipt":str(q5_receipt.relative_to(args.output)),"packet_sha256":earlier["packet_sha256"],
                "input_sha256":q5_query["input_sha256"],"noise":q5_query["noise"],
                "returned_50_f32_sha256":numeric_sha(q5_returns)}}


def capture(args):
    doc = read_object(args.source_receipt)
    require(doc["schema"] == SCHEMA and doc["source_index_sha256"] == q5.INDEX_SHA
            and doc["observability_sha256"] == OBSERVABILITY_SHA
            and doc["content_sha256"] == digest_json({k:v for k,v in doc.items() if k != "content_sha256"}),
            "The verified Q6 source receipt differs")
    rows = {r["seed"]:r for r in doc["cases"]}
    require(set(rows) == set(SEEDS) and all(rows[s]["artifact_sha256"]["episode.json"] == q5.CASES[s][3] for s in SEEDS),
            "The observed two-case Q6 panel differs")
    sources = {s:q5.runtime_source(args.source_run,rows[s]) for s in SEEDS}
    runtime = args.runtime_root
    for protected in (args.source_run,runtime/"model",runtime/"RoboTwin",runtime/"lingbot-vla"):
        require(not args.output.is_relative_to(protected) and not protected.is_relative_to(args.output),"Choose new output outside official inputs")
    require(not args.output.exists(),"Choose a new capture output directory")
    sys.path.insert(0,str(runtime/"lingbot-vla"))
    from deploy.websocket_client_policy import WebsocketClientPolicy

    client = WebsocketClientPolicy(host="127.0.0.1",port=args.port)
    try:
        server = client.get_server_metadata()
    finally:
        close = getattr(client,"close",None)
        (close if callable(close) else client._ws.close)()
    require(server["variant"] == "original" and server["model_sha256"] == q5.prefix.trial.paired.SOURCE_SHA
            and server["lingbot_commit"] == q5.phases.archive.atlas.LINGBOT_REVISION
            and server["gpu_name"] == "NVIDIA L4" and server["policy_precision"] == "bfloat16"
            and all(gpu_uuid(server["gpu_uuid"]) == gpu_uuid(sources[s][2]["gpu_uuid"]) for s in SEEDS),
            "Q6 capture requires the archived physical L4 and pinned original server before forwarding")
    reference = q5.prefix.trial.paired.load_phase1(q5.prefix.trial.locked.WSP/"phase1/phase1_eval.py")
    args.output.mkdir(parents=True,exist_ok=False)
    origin, results, native = Path.cwd(), [], []
    for seed in SEEDS:
        try:
            row = capture_case(args,rows[seed],sources[seed],server,reference,args.output/f"{TASK}_{seed}_q{CHUNK}")
        except Exception as error:
            row = {"seed":seed,"status":"capture_error","error":f"{type(error).__name__}: {error}"}
        finally:
            os.chdir(origin)
        results.append(row)
        native.append({"task":TASK,"seed":seed,"chunk":CHUNK,"role":rows[seed]["role"],
                       **{k:row[k] for k in ("status","receipt","matching_archived_queries") if k in row}})
        write_report({"schema":q5.prefix.SCHEMA,"scope":"Observed original mug Q6; outcome labels are archival",
                      "records":native},args.output/"capture_summary.json")
        write_report({"schema":SCHEMA,"source_receipt_sha256":q5.file_sha(args.source_receipt),
                      "scope":"Same-L4 original through completed action 301; no scored fresh episode",
                      "results":results,"complete":len(results)==len(SEEDS) and all(r["status"]=="captured" for r in results)},
                     args.output/"mug_q6_capture.json")
        print(json.dumps({"seed":seed,"status":row["status"]}),flush=True)
    return int(any(r["status"] != "captured" for r in results))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--source-only",action="store_true")
    mode.add_argument("--capture",action="store_true")
    for key in ("index","archive-root","observability","public-l4-receipt","source-run","source-receipt","runtime-root","output"):
        parser.add_argument("--"+key,type=lambda value:Path(value).resolve())
    parser.add_argument("--port",type=int,default=8040)
    args = parser.parse_args()
    if args.source_only:
        if not (args.index and args.observability and args.public_l4_receipt and args.output):
            parser.error("Source audit requires the public index, observability proof, L4 receipt and output")
        result = source_only(args)
        write_report(result,args.output)
        print(json.dumps({"verified_seeds":list(SEEDS),"receipt_sha256":q5.file_sha(args.output)}))
        return 0
    if not (args.source_run and args.source_receipt and args.runtime_root and args.output and 0<args.port<65536):
        parser.error("Capture requires the restored public run, source receipt, runtime, new output and service port")
    return capture(args)


if __name__ == "__main__":
    raise SystemExit(main())
