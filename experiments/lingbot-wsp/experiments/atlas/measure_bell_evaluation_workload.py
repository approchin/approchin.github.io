#!/usr/bin/env python3
"""Summarize frozen Bell evaluation timing without emitting outcomes or scene evidence."""

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from statistics import median

from summarize import require, write_report


PROGRESS_SCHEMA = "wsp-sealed-bell-single-device-supervisor-v1"
LOCKS = ("candidate_lock_sha256","allocation_seal_sha256")


def read(path):
    return json.loads(path.read_bytes())


def utc(value):
    return datetime.fromisoformat(value.replace("Z","+00:00"))


def loading_times(path, locks, through):
    pending = None
    completed = []
    with path.open(encoding="utf-8",errors="replace") as log:
        for line in log:
            if not line.startswith('{"schema":"'+PROGRESS_SCHEMA+'"') or len(line)>9000:
                continue
            row = json.loads(line)
            if tuple(row[k] for k in LOCKS)!=locks:
                continue
            stamp = utc(row["utc"])
            if stamp>through:
                continue
            identity = row.get("active_batch_zero_based"),row.get("active_arm")
            if row["state"]=="loading":
                pending = identity,stamp
            elif row["state"]=="running" and pending and pending[0]==identity:
                start = pending[1]
                seconds = (stamp-start).total_seconds()
                require(seconds>=0,"Negative startup duration")
                completed.append((start,seconds))
                pending = None
    return completed


def official_timing(run_root, public, progress, sampled):
    rows = []
    for path in run_root.glob("*/*/click_bell/rollouts/*/episode.json"):
        slot = path.parents[3]
        meta_path = path.parent/"atlas.json"
        summary = slot/"summary.json"
        if not meta_path.is_file() or not summary.is_file():
            continue
        commit = read(summary)
        if not (commit["complete"] is True and commit["scored"]==1 and commit["tasks"]["click_bell"]["scored"]==1):
            continue
        record,meta,run = read(path),read(meta_path),read(slot/"run.json")
        closed = utc(record["completed_utc"])
        if closed>sampled:
            continue
        protocol = run["protocol"]
        require(protocol["split"]=="held_out" and protocol["study_commitment_sha256"]==public["commitment_sha256"]
                and protocol["candidate_lock_sha256"]==progress["candidate_lock_sha256"]
                and protocol["arm"]["variant"] in progress["assigned"]
                and read(slot/"server-source.json")["gpu_name"]=="NVIDIA L4", "Timing slot belongs to a different study or device type")
        query,action = [],[]
        with (path.parent/"trajectory.jsonl").open() as trace:
            for event in map(json.loads,trace):
                if event.get("event")=="policy_chunk":
                    query.append(event["round_trip_s"])
                elif event.get("event")=="executed_action":
                    action.append(event["duration_s"])
        expert,rollout = meta["expert_elapsed_s"],record["elapsed_s"]
        require(len(query)==record["policy_queries"] and len(query)>0 and len(action)==record["timesteps"]
                and all(type(v) in (float,int) and math.isfinite(v) and v>=0 for v in [expert,rollout,*query,*action])
                and sum(query)+sum(action)<=rollout, "Invalid interval in original timing receipt")
        rows.append({"start":utc(run["started_utc"]),"close":closed,"expert":expert,
                     "rollout":rollout,"policy":sum(query),"actions":sum(action),"queries":len(query)})
    require(rows,"There are no completed timing records yet")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-root",type=Path,default=Path("/content/lingbot_v1_wsp"))
    parser.add_argument("--custody-root",type=Path,default=Path("/content/bell_final_custodian_wsp"))
    parser.add_argument("--output",type=Path)
    args = parser.parse_args()
    atlas = args.runtime_root/"failure_atlas"
    custody = args.custody_root
    public = read(custody/"public-commitment.json")
    notice = read(atlas/"bell_final_expert_preflights_retry_job.json")
    progress = read(custody/"supervisor/progress.json")
    seal = read(atlas/"bell_final_public_seal_summary.json")
    locks = tuple(progress[k] for k in LOCKS)
    require(progress["schema"]==PROGRESS_SCHEMA and locks==tuple(seal[k] for k in LOCKS)
            and public["commitment_sha256"]==seal["study_commitment_sha256"]
            and progress["assigned_total"]==540 and progress["assigned"]==seal["assigned_counts"]
            and Path(public["study_id"]).name==public["study_id"], "Active timing study identity differs")
    sampled = datetime.now(timezone.utc)
    rows = official_timing(custody/"results"/public["study_id"]/"held_out",public,progress,sampled)
    end = max(r["close"] for r in rows)
    start = min(r["start"] for r in rows)
    loads = loading_times(Path(notice["log"]),locks,end)
    began = min([start]+[t for t,_ in loads])
    expert = sum(r["expert"] for r in rows)
    rollout = sum(r["rollout"] for r in rows)
    rpc = sum(r["policy"] for r in rows)
    action = sum(r["actions"] for r in rows)
    setup = sum(s for _,s in loads)
    elapsed = (end-began).total_seconds()
    result = {"schema":"wsp-bell-evaluation-timing-v1","sampled_at_utc":sampled.isoformat(timespec="seconds"),
              "official_rows_with_timing":len(rows),"official_rollouts_reported":progress["committed_files"],
              "policy_requests_counted":sum(r["queries"] for r in rows),"wall_seconds_through_last_completed_case":round(elapsed,2),
              "expert_setup_and_check_seconds":round(expert,2),"policy_roundtrip_seconds":round(rpc,2),
              "official_action_execution_and_immediate_render_seconds":round(action,2),
              "other_official_episode_seconds":round(rollout-rpc-action,2),
              "policy_load_and_admission_seconds":round(setup,2),"completed_load_and_admission_cycles":len(loads),
              "median_load_and_admission_seconds":median([s for _,s in loads]) if loads else None,
              "wall_seconds_outside_committed_expert_and_episode_intervals":round(elapsed-expert-rollout,2),
              "median_policy_roundtrip_seconds_per_episode":round(median(r["policy"] for r in rows),2),
              "median_action_execution_and_immediate_render_s_per_episode":round(median(r["actions"] for r in rows),2),
              "scope":"All completed official arms pooled. The wall time outside committed cases includes setup, waits and restarts. Loading is an auxiliary supervisor interval through the first count after worker launch; part can overlap the first case. Load admission includes metadata and exposure checks."}
    if args.output:
        write_report(result,args.output)
    print(json.dumps(result,sort_keys=True),flush=True)


if __name__=="__main__":
    try:
        main()
    except Exception as error:
        safe_messages = {"Negative startup duration", "Timing slot belongs to a different study or device type",
                         "Invalid interval in original timing receipt", "There are no completed timing records yet",
                         "Active timing study identity differs"}
        event = {"state":"timing_summary_not_verified","exception_class":type(error).__name__}
        if str(error) in safe_messages:
            event["check"] = str(error)
        print(json.dumps(event),flush=True)
        raise SystemExit(2) from None
