#!/usr/bin/env python3
"""Measure committed original Atlas throughput on the current physical L4."""

import argparse
from collections import Counter
from datetime import datetime, timedelta
import hashlib
import json
from math import isfinite
from pathlib import Path, PurePosixPath
from statistics import median
import tarfile

from assemble_observed_failure_atlas import sha
from inspect_failure_candidates import check_protocol
from summarize import CHECKPOINT_SHA, DEFAULT_CATALOG, digest_json, official_tasks, read_object, require, write_report


PUBLIC_VALIDATION = (
    "7757e93d5423d0eac7590e33b06b5a451a7ab49ec2912f38afde54e89014daf2",
    "d58e3325896eeb60cc0874a87c430e77ce8babdf9aa399aa73e933555cdaa759",
)
PUBLIC_VALIDATION_DRIVE_PACKS = (
    PUBLIC_VALIDATION[0],
    "5c23ea5a8848dd440744fbad018b50d541e3b0268d49ef84a6c3a3b99b9632d5",
    "a9bd71ac9746cc7073c822b3fd0fe8fdd54a08630c2a76e3f3486f4c468cd23c",
)


def utc(value):
    return datetime.fromisoformat(value.replace("Z","+00:00"))


def original_episodes(index_path):
    index = read_object(index_path)
    committed, server, rows = {},{},{}
    for seq,arc in enumerate(index["archive_order"]):
        require(Path(arc["name"]).name==arc["name"],"Unexpected archive name")
        path = index_path.parent/arc["name"]
        require(path.stat().st_size==arc["bytes"] and sha(path)==arc["sha256"],"Archived bytes differ")
        with tarfile.open(path,"r|gz") as archive:
            member = archive.next()
            require(member and member.name=="snapshot_manifest.json" and member.isfile(),"Missing manifest in Atlas archive")
            manifest = json.load(archive.extractfile(member))
            current, added = manifest["committed"],manifest["includes"]
            require(manifest["schema"]=="lingbot-atlas-archive-v1" and manifest["baseline_target"]==5000
                    and len(added)==len(set(added))==arc["new_episodes"] and len(current)==arc["cumulative_episodes"]
                    and set(added)==current.keys()-committed.keys()
                    and all(current[key]==row for key,row in committed.items()),"Atlas checkpoints differ from the expected chain")
            lookup = {current[key]["path"]:(key,current[key]) for key in added}
            found,protocols = set(),set()
            while entry := archive.next():
                if not entry.isfile():
                    continue
                name = PurePosixPath(entry.name)
                if len(name.parts)==3 and name.parts[0]=="runs" and name.name=="run.json":
                    task = name.parts[1]
                    check_protocol(json.load(archive.extractfile(entry)),task,diagnose=False)
                    protocols.add(task)
                elif len(name.parts)==3 and name.parts[0]=="runs" and name.name=="stages.jsonl":
                    for line in archive.extractfile(entry):
                        event = json.loads(line)
                        if event["event"]!="policy_connected":
                            continue
                        require(event["task"]==name.parts[1],"Stage refers to a different task")
                        meta = event["metadata"]
                        if meta.get("variant")!="original" or meta.get("model_sha256")!=CHECKPOINT_SHA:
                            continue
                        key = event["task"],event["attempt_id"]
                        identity = meta["gpu_name"],meta["gpu_uuid"].removeprefix("GPU-").lower()
                        require(key not in server or server[key]==identity,"Original server changed within an attempt")
                        server[key] = identity
                elif entry.name in lookup:
                    slot, receipt = lookup[entry.name]
                    blob = archive.extractfile(entry).read()
                    ep = json.loads(blob)
                    require(hashlib.sha256(blob).hexdigest()==receipt["sha256"] and ep["actual_seed"]==receipt["actual_seed"]
                            and ep["official_success"] is receipt["official_success"] and ep["task"]==slot.split("/",1)[0]
                            and ep["setting"]=="demo_randomized" and ep["instruction_type"]=="unseen" and slot not in found,
                            "Original episode identity differs")
                    found.add(slot)
                    key = ep["task"],ep["actual_seed"]
                    require(key not in rows,"Repeated original task and effective seed")
                    rows[key] = {"attempt":(ep["task"],ep["attempt_id"]),"completed":utc(ep["completed_utc"]),
                                 "rollout":ep["elapsed_s"],"snapshot":seq}
            require(found==set(added) and all(k.split("/",1)[0] in protocols for k in found),"Missing original protocol or episode")
        committed = current
    require(len(rows)==len(committed)==index["coverage"]["official_scored_episodes"],"Original episode coverage differs")
    require(all(r["attempt"] in server for r in rows.values()),"An original episode has no device receipt")
    for row in rows.values():
        row["server"] = server[row["attempt"]]
    return rows,index,digest_json(manifest)


def observed_rate(start, records):
    commits = [start,*(r["completed"] for r in records)]
    end = commits[-1]
    require(all(a<=b for a,b in zip(commits,commits[1:])),"Completion clock order differs")
    seconds = (end-start).total_seconds()
    require(seconds>0,"Missing positive observation window")
    gaps = [((b-a).total_seconds(),a,b) for a,b in zip(commits,commits[1:])]
    return {"official_completions":len(records),"window_starts_utc":start.isoformat(),"window_ends_utc":end.isoformat(),
            "wall_seconds":round(seconds,3),"official_completions_per_hour":round(3600*len(records)/seconds,3),
            "median_official_policy_rollout_seconds":round(median(r["rollout"] for r in records),3),
            "median_intercommit_seconds":round(median(gap[0] for gap in gaps),3),
            "longest_intercommit_gaps":[{"seconds":round(duration,3),"from_utc":first.isoformat(),"to_utc":last.isoformat()}
                                       for duration,first,last in sorted(gaps,reverse=True)[:3]]}


def public_validation_overlap(paths,device,gaps):
    require(tuple(sha(p) for p in paths) in (PUBLIC_VALIDATION,PUBLIC_VALIDATION_DRIVE_PACKS),
            "Expected the observed Bell validation archives in verified order")
    intervals = []
    for path in paths:
        provenance,cases = {},[]
        with tarfile.open(path) as archive:
            for member in archive:
                name = PurePosixPath(member.name)
                if not member.isfile() or name.parts[0] not in ("original","candidate"):
                    continue
                if name.name=="server-source.json":
                    row = json.load(archive.extractfile(member))
                    provenance[name.parent] = row["gpu_name"],row["gpu_uuid"].removeprefix("GPU-").lower()
                elif name.name=="episode.json" and "rollouts" in name.parts:
                    row = json.load(archive.extractfile(member))
                    require(row["task"]=="click_bell" and row["setting"]=="demo_randomized","Unexpected public scored case")
                    cases.append((name,utc(row["completed_utc"]),row["elapsed_s"]))
        for name,end,seconds in cases:
            owners = {provenance[parent] for parent in name.parents if parent in provenance}
            require(len(owners)==1,"Public Bell case has no unique resource receipt")
            if device in owners:
                intervals.append((end-timedelta(seconds=seconds),end,name.parts[0]))
    out = []
    for gap in gaps:
        start,stop = (utc(gap[key]) for key in ("from_utc","to_utc"))
        finished = Counter(arm for _,ended,arm in intervals if start<ended<=stop)
        within = sorted((max(a,start),min(b,stop)) for a,b,_ in intervals if a<stop and b>start)
        cursor,covered = start,0.
        for a,b in within:
            covered += max(0.,(b-max(cursor,a)).total_seconds())
            cursor = max(cursor,b)
        out.append({**gap,"public_validation_commits_inside":dict(finished),
                    "overlapping_public_validation_episode_wall_seconds":round(covered,3)})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index",type=Path,required=True)
    parser.add_argument("--gpu-uuid",required=True,help="Physical L4 used by the approved Colab runtime")
    parser.add_argument("--recent-increments",type=int,default=4)
    parser.add_argument("--public-bell-archives",nargs="+",type=Path)
    parser.add_argument("--available-cu",type=float)
    parser.add_argument("--cu-per-hour",type=float)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    rows,index,head = original_episodes(args.index)
    device = "NVIDIA L4",args.gpu_uuid.removeprefix("GPU-").lower()
    counts = Counter(t for t,_ in rows)
    tasks = sorted(official_tasks(DEFAULT_CATALOG))
    require(set(counts)==set(tasks) and all(n<=100 for n in counts.values()),"Invalid per-task target ledger")
    exact = sorted((r for r in rows.values() if r["server"]==device),key=lambda r:r["completed"])
    cutoff = len(index["archive_order"])-args.recent_increments
    require(0<cutoff<len(index["archive_order"]),"Select a proper recent subset of archived checkpoints")
    past = [r for r in exact if r["snapshot"]<cutoff]
    recent = [r for r in exact if r["snapshot"]>=cutoff]
    require(past and recent and len(recent)==sum(a["new_episodes"] for a in index["archive_order"][cutoff:])
            and max(r["completed"] for r in past)<=min(r["completed"] for r in recent),
            "Recent checkpoint arrivals do not form a chronological all-L4 window")
    recent_rate = observed_rate(past[-1]["completed"],recent)
    full_rate = observed_rate(exact[0]["completed"],exact[1:])
    remaining = sum(100-counts[t] for t in tasks)
    result = {"schema":"wsp-original-atlas-device-throughput-v1","official_committed":len(rows),"official_remaining":remaining,
              "official_target":5000,"tasks":len(tasks),"current_physical_l4_observed_commits":len(exact),
              "current_physical_l4_observed_tasks":len({t for (t,_),r in rows.items() if r["server"]==device}),
              "devices_in_archived_original_timing":dict(Counter(r["server"][0] for r in rows.values())),
              "source_index_sha256":sha(args.index),"source_checkpoint_sha256":head,
              "recent_l4_interval":recent_rate,"full_l4_observed_interval":full_rate,
              "projected_hours_at_recent_observed_rate":round(remaining/recent_rate["official_completions_per_hour"],2),
              "projected_hours_at_full_observed_rate":round(remaining/full_rate["official_completions_per_hour"],2),
              "scope":"Completion-clock throughput from committed official original Atlas rollouts. The intervals include observed gaps. Policy rollout timings exclude expert checks. The projections hold the measured throughput rates fixed."}
    if args.public_bell_archives:
        result["public_validation_inside_largest_recent_gaps"] = public_validation_overlap(
            args.public_bell_archives,device,recent_rate["longest_intercommit_gaps"])
    if args.available_cu is not None or args.cu_per_hour is not None:
        require(args.available_cu is not None and args.cu_per_hour is not None
                and all(isfinite(v) and v>0 for v in (args.available_cu,args.cu_per_hour)),
                "Supply a positive finite balance and hourly rate together")
        available_hours = args.available_cu/args.cu_per_hour
        result["compute_capacity_snapshot"] = {"balance_cu":args.available_cu,"rate_cu_per_hour":args.cu_per_hour,
                "hours_at_observed_charge_rate":round(available_hours,2),
                "baseline_completions_per_hour_required_with_full_current_balance":round(remaining/available_hours,2),
                "baseline_cu_at_recent_observed_rate":round(remaining*args.cu_per_hour/recent_rate["official_completions_per_hour"],2),
                "baseline_cu_at_full_observed_rate":round(remaining*args.cu_per_hour/full_rate["official_completions_per_hour"],2)}
    write_report(result,args.output)
    print(json.dumps(result,sort_keys=True))


if __name__=="__main__":
    main()
