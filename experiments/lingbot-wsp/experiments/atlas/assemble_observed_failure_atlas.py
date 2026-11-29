#!/usr/bin/env python3
"""Join audited official Atlas outcomes with action-end physical failure observations."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path, PurePosixPath
import tarfile

from inspect_failure_candidates import check_protocol
from restore_baseline import member_path
from summarize import DEFAULT_CATALOG, digest_json, official_tasks, read_object, require, wilson_interval, write_report


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b""):
            digest.update(chunk)
    return digest.hexdigest()


def committed_scenes(index_path, index):
    previous, rows = {}, {}
    for spec in index["archive_order"]:
        name = spec["name"]
        require(Path(name).name == name,"Unexpected Atlas archive name")
        path = index_path.parent/name
        require(path.stat().st_size == spec["bytes"] and sha(path) == spec["sha256"],"Atlas archive bytes differ")
        with tarfile.open(path,"r|gz") as bundle:
            first = bundle.next()
            require(first and first.isfile() and first.name == "snapshot_manifest.json","Missing snapshot manifest")
            manifest = json.load(bundle.extractfile(first))
            commits, added = manifest["committed"],manifest["includes"]
            require(manifest["schema"]=="lingbot-atlas-archive-v1" and manifest["baseline_target"]==5000
                    and len(added) == len(set(added)) == spec["new_episodes"]
                    and len(commits) == spec["cumulative_episodes"]
                    and set(added) == commits.keys()-previous.keys()
                    and all(commits[key]==row for key,row in previous.items()), "Invalid cumulative Atlas release")
            members = {member_path(commits[slot]["path"]):slot for slot in added}
            atlas_members = {path.with_name("atlas.json"):slot for path,slot in members.items()}
            protocols, found, metadata = set(),set(),{}
            while member := bundle.next():
                if not member.isfile():
                    continue
                name_path = member_path(member.name)
                if len(name_path.parts)==3 and name_path.parts[0]=="runs" and name_path.name=="run.json":
                    task = name_path.parts[1]
                    check_protocol(json.load(bundle.extractfile(member)), task, diagnose=False)
                    protocols.add(task)
                if name_path in atlas_members:
                    slot = atlas_members[name_path]
                    raw = bundle.extractfile(member).read()
                    meta = json.loads(raw)
                    require(slot not in metadata and meta["task"]==slot.split("/",1)[0]
                            and meta["actual_seed"]==commits[slot]["actual_seed"]
                            and meta["official_success"] is commits[slot]["official_success"], "Archived analysis metadata differs")
                    metadata[slot] = {"atlas_sha256":hashlib.sha256(raw).hexdigest(),"failure_stage":meta["failure_stage"],
                                      "failure_mode":meta["failure_mode"]}
                if name_path not in members:
                    continue
                slot = members[name_path]
                receipt = commits[slot]
                raw = bundle.extractfile(member).read()
                ep = json.loads(raw)
                require(str(name_path)==receipt["path"] and hashlib.sha256(raw).hexdigest()==receipt["sha256"]
                        and ep["task"]==slot.split("/",1)[0] and ep["actual_seed"]==receipt["actual_seed"]
                        and ep["official_success"] is receipt["official_success"] and type(ep["official_success"]) is bool
                        and ep["setting"]=="demo_randomized" and ep["instruction_type"]=="unseen"
                        and slot not in found,"Original official episode differs")
                key = ep["task"],ep["actual_seed"]
                require(key not in rows,"Repeated original task and effective seed")
                found.add(slot)
                rows[key] = {"success":ep["official_success"],"steps":ep["timesteps"],"archive":name,
                             "episode_member":str(name_path),"episode_sha256":receipt["sha256"],
                             "scene_parameters":ep["scene_parameters"]}
            require(found==set(added)==metadata.keys() and all(slot.split("/",1)[0] in protocols for slot in found),
                    "Original archive is incomplete or lacks protocol evidence")
            for slot,meta in metadata.items():
                rows[slot.split("/",1)[0],commits[slot]["actual_seed"]].update(meta)
        previous = commits
    require(len(rows)==len(previous),"Cumulative original episode count differs")
    return rows,digest_json(manifest)


def observed_rows(physical):
    direct = physical["examined_tasks"]
    manipulation = physical["manipulation_diagnostics"]["tasks"]
    require(not (direct.keys() & manipulation.keys()),"Physical task summaries overlap")
    rows = {}
    for task,item in direct.items():
        for row in item["episodes"]:
            key = task,row["seed"]
            require(key not in rows,"Duplicate directly measured scene")
            rows[key] = {"archive":row["archive"],"success":row["success"],"steps":row["steps"],
                         "episode_member":str(PurePosixPath(row["physics_member"]).with_name("episode.json")),
                         "scene_parameters":row["scene_parameters"],"basis":"direct_task_predicates",
                         "pattern":row["measurements"]["pattern"],"measurements":row["measurements"]}
    for task,item in manipulation.items():
        for row in item["episodes"]:
            key = task,row["seed"]
            require(key not in rows,"Duplicate manipulation measurement scene")
            rows[key] = {"archive":Path(row["source"]).name,"success":row["official_success"],"steps":row["steps"],
                         "episode_member":str(PurePosixPath(row["episode_directory"])/"episode.json"),
                         "episode_sha256":row["artifact_sha256"]["episode.json"],
                         "atlas_sha256":row["artifact_sha256"]["atlas.json"],
                         "scene_parameters":row["scene_parameters"],"basis":"task_specific_manipulation_predicates",
                         "pattern":row["measurements"]["observed_pattern"],"measurements":row["measurements"]}
    return rows


def specific_observation(task, row, mug):
    source, measured = row["pattern"],row["measurements"]
    if task=="hanging_mug":
        opening = mug["samples"]["first_full_open"]
        failed = opening["failed_components"]
        require(failed and set(failed) <= {"x","y","z"},"Incomplete sampled mug opening evidence")
        return "mug_first_full_open_outside_"+"_".join(failed),"first_sampled_full_open",opening
    if task=="turn_switch" and source=="geometry_never_sampled":
        require(measured["peak_joint0_rad"] <= measured["required_joint0_rad"],"Switch threshold evidence differs")
        return "switch_joint_threshold_not_sampled","all_action_ends",{k:measured[k] for k in
                ("peak_action","peak_joint0_rad","required_joint0_rad","contacts")}
    if task in {"blocks_ranking_rgb","blocks_ranking_size"} and source=="geometry_never_sampled":
        require(measured["first_order_and_spacing"] is None,"Ranking spacing and order evidence differs")
        pattern = ("correct_block_x_order_not_sampled" if measured["first_correct_x_order"] is None
                   else "correct_block_x_order_sampled_without_joint_spacing")
        return pattern,"all_action_ends",{k:measured[k] for k in
                ("first_correct_x_order","required_adjacent_xy_mm","best_order_and_spacing")}
    if task=="adjust_bottle" and source=="geometry_never_sampled":
        k = measured["first_height_action"] is not None,measured["first_side_action"] is not None
        pattern = {(False,False):"bottle_height_and_target_side_never_sampled",
                   (False,True):"bottle_height_not_sampled",(True,False):"target_side_not_sampled",
                   (True,True):"height_and_target_side_never_coincided"}[k]
        return pattern,"all_action_ends",{key:measured[key] for key in
                ("first_height_action","first_side_action","required_z_mm","peak_z_mm","best_action","best_margin_mm")}
    if task=="place_phone_stand" and source in {"geometry_never_sampled","geometry_only_when_other_condition_absent"}:
        pattern = ("phone_placement_box_not_sampled" if source=="geometry_never_sampled"
                   else "phone_placement_box_sampled_without_both_grippers_open")
        return pattern,"all_action_ends",{k:measured[k] for k in ("halfwidths_mm","best_geometry","best_with_both_open")}
    return source,"all_action_ends",{}


def assemble(index_file, stats_file, physics_file, mug_file):
    index, stats, physical, mug = map(read_object,(index_file,stats_file,physics_file,mug_file))
    head = stats["source"]["head_manifest_sha256"]
    recorded = physical["physical_coverage_audit"]
    require(head==recorded["public_checkpoint_manifest_sha256"]==mug["atlas_manifest_sha256"]
            and sha(index_file)==mug["source_index_sha256"], "Observation inputs refer to different Atlas checkpoints")
    require(digest_json({k:v for k,v in mug.items() if k!="content_sha256"})==mug["content_sha256"],"Mug release source changed")
    official, manifest_sha = committed_scenes(index_file,index)
    observations = observed_rows(physical)
    require(manifest_sha==head and observations.keys()==official.keys(),"Exact original cases do not match the physical report")
    mug_rows = {r["seed"]:r for r in mug["episodes"]}
    require(set(mug_rows)=={seed for task,seed in official if task=="hanging_mug"},"Mug source does not match the original task roster")
    counts, cases, evidence_counts = defaultdict(Counter),defaultdict(list),Counter()
    for (task,seed),native in sorted(official.items()):
        row = observations[task,seed]
        fields = ("success","steps","archive","episode_member","scene_parameters")
        require(all(row[k]==native[k] for k in fields)
                and row.get("episode_sha256",native["episode_sha256"]) == native["episode_sha256"]
                and row.get("atlas_sha256",native["atlas_sha256"]) == native["atlas_sha256"],"Physical case identity differs")
        counts[task]["successful" if native["success"] else "failed"] += 1
        if native["success"]:
            continue
        extra = mug_rows.get(seed) if task=="hanging_mug" else None
        if extra is not None:
            require(extra["episode_member"]==native["episode_member"] and extra["official_success"] is False
                    and extra["artifact_sha256"]["episode.json"]==native["episode_sha256"],"Mug opening case differs")
        label, window, measured = specific_observation(task,row,extra)
        cases[task].append({"seed":seed,"pattern":label,"source_pattern":row["pattern"],"sample_window":window,
                           "physical_evidence":measured,"basis":row["basis"],"archive":row["archive"],
                           "episode_member":native["episode_member"],"official_episode_sha256":native["episode_sha256"],
                           "original_failure_stage":native["failure_stage"],"original_failure_mode":native["failure_mode"],
                           "archived_atlas_sha256":native["atlas_sha256"],
                           "missing_observations":row["measurements"].get("missing_observations",{})})
        evidence_counts[window]+=1
    tasks = sorted(official_tasks(DEFAULT_CATALOG))
    require(set(tasks)==set(counts)==set(stats["per_task"]),"Atlas task catalog differs")
    results = {}
    for task in tasks:
        stat = stats["per_task"][task]
        passed,failed = counts[task]["successful"],counts[task]["failed"]
        n = passed+failed
        bounds = wilson_interval(passed,n)
        require((stat["successes"],stat["failures"],stat["n"])==(passed,failed,n)
                and bounds==stat["success_rate_wilson95"],"Per-task official statistics differ")
        require(Counter(row["original_failure_stage"] for row in cases[task])==stat["failure_stages"]
                and Counter(row["original_failure_mode"] for row in cases[task])==stat["failure_modes"],
                "Recorded Atlas failure labels differ from the baseline summary")
        by_pattern = Counter(row["pattern"] for row in cases[task])
        results[task] = {"episodes":n,"successes":passed,"failures":failed,"success_rate":passed/n,"wilson95":bounds,
                         "original_recorded_failure_modes":stat["failure_modes"],"original_recorded_failure_stages":stat["failure_stages"],
                         "sampled_failure_patterns":{name:{"count":count,"share_of_failures":count/failed}
                                                     for name,count in by_pattern.most_common()},"failure_cases":cases[task]}
    total_failures = sum(r["failures"] for r in results.values())
    require(total_failures==sum(evidence_counts.values())==recorded["official_failures"],"Incomplete observed failures")
    return {"schema":"wsp-observed-original-failure-atlas-v1","original_model":"Official LingBot-VLA RoboTwin post-train checkpoint",
            "scope":"Original randomized Atlas at the recorded checkpoint. Wilson intervals describe the currently recorded cases per task.",
            "interpretation":"Physical observations use action ends, with mug geometry sampled at first full opening. The official scorer can observe intermediate simulation states. Pattern shares use each task's official failures as denominator. The observed conditions support diagnosis of behavior and hypothesis selection.",
            "committed_manifest_sha256":head,"source_sha256":{"recovery_index":sha(index_file),"statistics":sha(stats_file),
                "physical_diagnostics":sha(physics_file),"mug_release_phases":sha(mug_file)},
            "official_episodes":len(official),"official_successes":len(official)-total_failures,"official_failures":total_failures,
            "observed_tasks":len(tasks),"original_recorded_unclassified_behavior":stats["overall"]["failures_without_identified_behavior_type"],
            "physical_observations_by_sample_window":dict(evidence_counts),"tasks":results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("index","stats","physical","mug-release","output","summary-csv"):
        parser.add_argument("--"+name,type=Path,required=True)
    args = parser.parse_args()
    report = assemble(args.index,args.stats,args.physical,args.mug_release)
    write_report(report,args.output)
    with args.summary_csv.open("x",encoding="utf-8-sig",newline="") as output:
        rows = csv.writer(output)
        rows.writerow(("task","episodes","successes","failures","success_rate","wilson95_lower","wilson95_upper","sampled_patterns_json"))
        for task,r in report["tasks"].items():
            rows.writerow((task,r["episodes"],r["successes"],r["failures"],r["success_rate"],*r["wilson95"],
                           json.dumps(r["sampled_failure_patterns"],ensure_ascii=False,sort_keys=True)))


if __name__=="__main__":
    main()
