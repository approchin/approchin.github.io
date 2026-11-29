#!/usr/bin/env python3
"""Measure Q2 bottle state and subsequent issued actions in original Randomized episodes.

Pass --development the run34 collection work directory or its published .tgz.
For the historical cohort pass --observed followed by original atlas snapshots.
--json includes each completed post-Q2 action and event locations. The archive
and run inputs are read-only. --self-test exercises synthetic timelines only.
"""

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import gzip
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import tempfile
import xml.etree.ElementTree as ET

import numpy as np

import audit_capture
import collect_bottle_development as collection
import hammer_kinematics as fk
import inspect_failure_candidates as archive
import measure_atlas_manipulation as manipulation
from summarize import CHECKPOINT_SHA, LINGBOT_REVISION, read_object, require


TASKS = set(manipulation.PICK)
EVIDENCE_FILES = {"episode.json", "atlas.json", "physics.jsonl.gz", "trajectory.jsonl"}
SIDES = ("left", "right")
SCHEMA = "wsp-original-bottle-q2-physical-screen-v1"
SERIES_FIELDS = ["action", "left_raw_grip", "left_applied_grip", "left_joint7_mm", "left_joint8_mm",
    "left_finger_link_origins_separation_mm", "left_link7_origin_to_marker_mm", "left_link8_origin_to_marker_mm",
    "left_tcp_to_marker_mm", "left_driven_finger_contacts", "left_table_contact", "left_functional0_z_mm",
    "left_x_minus_goal_mm", "left_y_minus_goal_mm", "right_raw_grip", "right_applied_grip",
    "right_driven_finger_contacts", "right_table_contact", "right_functional0_z_mm",
    "right_x_minus_goal_mm", "right_y_minus_goal_mm"]


def first(mask, start=0):
    items = np.flatnonzero(mask[start:])
    return start+int(items[0]) if len(items) else None


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def jaw_geometry(urdf):
    """Finger link origins in the calibrated left TCP frame, not skin/contact surfaces."""
    raw = urdf.read_bytes()
    require(sha(raw) == fk.URDF_SHA256, "unexpected official ALOHA URDF")
    joints = {j.get("name"):j for j in ET.fromstring(raw).findall("joint")}
    geometry = []
    for name in ("fl_joint7", "fl_joint8"):
        j = joints[name]
        origin = j.find("origin")
        require(j.get("type") == "prismatic" and j.find("parent").get("link") == "fl_link6"
                and np.allclose(np.fromstring(origin.get("rpy"),sep=" "),0), "unexpected finger joint frame")
        # The pinned FK expresses the TCP in link6 as a 0.12 m +x translation.
        xyz = np.fromstring(origin.get("xyz"),sep=" ")-[.12,0.,0.]
        axis = np.fromstring(j.find("axis").get("xyz"),sep=" ")
        geometry.append((xyz,axis))
    return geometry


@contextmanager
def capture_root(path):
    if path.is_dir():
        yield path.parent if path.name == collection.TASK and (path/"run.json").is_file() else path
        return
    # audit_development validates media, full physics, deterministic noise and
    # NPZ action prefixes through its existing directory interface.
    with tempfile.TemporaryDirectory(prefix="wsp-bottle-audit-") as pos:
        root = Path(pos)
        with tarfile.open(path,"r|*") as bundle:
            for m in bundle:
                name = PurePosixPath(m.name)
                require(not name.is_absolute() and ".." not in name.parts, "unsafe archive member")
                if not name.parts or (name.parts[0] != collection.TASK and str(name) not in
                                      {"native_input_audit.json","collection_receipt.json"}):
                    continue
                if m.isdir():
                    continue
                require(m.isfile(), "linked or unsupported capture member")
                target = root.joinpath(*name.parts)
                target.parent.mkdir(parents=True,exist_ok=True)
                with bundle.extractfile(m) as src, target.open("xb") as dest:
                    shutil.copyfileobj(src,dest)
        yield root


def load_frames(raw):
    ep, meta = (json.loads(raw[name]) for name in ("episode.json","atlas.json"))
    require(all(ep[k] == meta.get(k) for k in archive.atlas.EPISODE_IDENTITY), "mixed episode metadata")
    telemetry = meta["telemetry"]
    require(telemetry["sha256"] == sha(raw["physics.jsonl.gz"]), "physical artifact hash mismatch")
    require(telemetry["status"]=="complete", "physical evidence incomplete")
    header,*frames = map(json.loads,gzip.decompress(raw["physics.jsonl.gz"]).splitlines())
    require(header["event"]=="initial" and header["state"]==telemetry["initial"], "reset receipt mismatch")
    initial = header["state"]
    states = [r["state"] for r in frames]
    trace = list(map(json.loads,raw["trajectory.jsonl"].splitlines()))
    actions = [r for r in trace if r["event"]=="executed_action"]
    queries = [r for r in trace if r["event"]=="paired_query"]
    require(len(states)==len(actions)==ep["timesteps"] and states and all(
        f["event"]=="executed_action" and f["timestep"]==s["action_index"]==a["timestep"]==j
        and a["chunk_index"]==j//50 and not s.get("missing")
        for j,(f,s,a) in enumerate(zip(frames,states,actions))), "unaligned actions and physical observations")
    require([(q["chunk_index"],q["timestep"]) for q in queries]==list(enumerate(range(0,len(states),50)))
            and len(queries)==ep["policy_queries"], "missing policy queries")
    return ep,initial,states,actions,queries


def physical_series(initial, states, actions, geometry):
    require(initial["grippers"]["left"]["finger_joint_names"]==["fl_joint7","fl_joint8"],
            "left finger order differs from pinned URDF")
    raw, applied = manipulation.command_data(states,actions)
    bodies = [initial["actors"][f"bottle{i}"]["body"] for i in (1,2)]
    fingers = [set(initial["grippers"][s]["driven_contact_bodies"]) for s in SIDES]
    table = [label for label in initial["scene_rigid_entities"] if label.rsplit("/",1)[-1]=="table"]
    require(len(table)==1 and bodies[0]!=bodies[1] and all(len(f)==2 for f in fingers),"ambiguous contact labels")
    pairs, tables = [], []
    for s in states:
        neighbors = [{name for row in s["contacts"] if body in row[:2] and row[2]>0
                      for name in row[:2] if name!=body} for body in bodies]
        pairs.append([len(n & labels) for n,labels in zip(neighbors,fingers)])
        tables.append([table[0] in n for n in neighbors])
    pairs = np.asarray(pairs)
    tables = np.asarray(tables)
    qfinger = np.array([s["grippers"]["left"]["finger_qpos"] for s in states])
    wrist = np.array([fk.measured_pose(s["tcp_world"]["left"]) for s in states])
    bottle = np.array([fk.measured_pose(s["objects"]["bottle1"]["pose"]) for s in states])
    config = initial["actors"]["bottle1"]["local_reference_data"]
    annotations = np.asarray(config["contact_points_pose"])[:,:3,3]*np.asarray(config["scale"])
    require(len(annotations)>0 and np.allclose(annotations,annotations[0],atol=1e-7,rtol=0),
            "grasp annotations have different origins")
    marker = (bottle @ np.r_[annotations[0],1])[:,:3]
    links = []
    for j,(offset,axis) in enumerate(geometry):
        local = offset + qfinger[:,j,None]*axis
        links.append(wrist[:,:3,3]+np.einsum("nij,nj->ni",wrist[:,:3,:3],local))
    points = np.array([[archive.functional(initial,s,f"bottle{i}",0) for i in (1,2)] for s in states])
    distances = np.column_stack([np.linalg.norm(links[0]-links[1],axis=1),
        np.linalg.norm(links[0]-marker,axis=1),np.linalg.norm(links[1]-marker,axis=1),
        np.linalg.norm(wrist[:,:3,3]-marker,axis=1)])*1000
    require(all(np.isfinite(a).all() for a in (distances,raw,applied,points,qfinger)), "nonfinite bottle sample")
    return raw,applied,pairs,tables,qfinger*1000,points,distances


def characterize(raw, applied, count, table, finger_mm, points, has_q2):
    """Classify from action 99 alone, then describe independent subsequent events."""
    n = len(raw)
    if not has_q2:
        return {"q2_state":"no_q2","completed_action99_exists":n>99,"followup_status":"query_not_issued",
                "events":None,"q2_input":None,"followup_actions":0}
    require(n>100,"issued Q2 needs at least one executed token")
    start = 100
    right_high_touch = (count[:,1]>=2) & (points[:,1,2]>.89)
    left_empty = (np.max(np.abs(finger_mm),axis=1)<=1.) & (applied[:,0]<.2) & (count[:,0]==0) & table[:,0]
    empty = left_empty & right_high_touch
    held = ((applied[:,0]<.2) & (count[:,0]>=2) & ~table[:,0] & (points[:,0,2]>.89)
            & right_high_touch & (applied[:,1]<.2))
    state = "empty_left" if empty[99] else "normal_hold" if held[99] else "other"
    anchor = {"action":99,"left_finger_qpos_mm":finger_mm[99].tolist(),"left_applied_grip":float(applied[99,0]),
              "left_fingers_touching":int(count[99,0]),"left_table_contact":bool(table[99,0]),
              "left_functional0_z_m":float(points[99,0,2]),"right_fingers_touching":int(count[99,1]),
              "right_functional0_z_m":float(points[99,1,2]),"right_applied_grip":float(applied[99,1])}
    raw_open = raw[:,0]>.8
    crossing = raw_open & np.r_[False,~raw_open[:-1]]
    first_crossing = first(crossing,start)
    earlier_close = np.r_[False,np.logical_or.accumulate(applied[:-1,0]<.2)]
    open_at = first(crossing & earlier_close,start)
    first_high = first(raw_open,start)
    bilateral = count[:,0]>=2
    onset = bilateral & np.r_[False,~bilateral[:-1]]
    later = np.flatnonzero(onset & (np.arange(n)>open_at)).tolist() if open_at is not None else []
    after_open = next(iter(later),None)
    prior_bilateral = np.r_[False,np.logical_or.accumulate(bilateral[:-1])]
    reacquisition = next((t for t in later if prior_bilateral[t]),None)
    reengaged = None
    scored_bout = None
    for t in later:
        breaks = first(~bilateral,t+1)
        bout_end = n if breaks is None else breaks
        closed = np.flatnonzero(applied[t:bout_end,0]<.2)
        if len(closed):
            scored_bout, reengaged = t, t+int(closed[0])
            break
    left_high = points[:,0,2]>.89
    upward_cross = left_high & np.r_[False,~left_high[:-1]]
    right_xy = (np.abs(points[:,1,:2]-[.06,-.105])<.1).all(axis=1)
    left_xy = (np.abs(points[:,0,:2]-[-.06,-.105])<.1).all(axis=1)
    high_after = first(upward_cross,reengaged+1) if reengaged is not None else None
    right_kept = right_high_touch & (applied[:,1]<.2)
    zleft = points[:,0,2]
    peak = start+int(np.argmax(zleft[start:]))
    postopen_peak = open_at+int(np.argmax(zleft[open_at:])) if open_at is not None else None
    return {"q2_state":state, "completed_action99_exists":True,"q2_input":anchor,
        "followup_status":"observed_to_official_termination", "followup_actions":n-start,
        "events":{
            "left_raw_already_over_0p8_at_input":bool(raw_open[99]),"first_raw_over_0p8":first_high,
            "first_left_raw_upcross_0p8":first_crossing,"first_left_raw_reopen_after_earlier_applied_close":open_at,
            "left_raw_open_max":float(max(raw[start:,0])),
            "first_applied_open_after_raw_upcross":first(applied[:,0]>.8,open_at) if open_at is not None else None,
            "left_first_finger_report_after_q2":first(count[:,0]>0,start),
            "left_first_bilateral_report_after_q2":first(bilateral,start),
            "left_new_bilateral_bout_after_open":after_open,
            "left_true_bilateral_recontact_after_open":reacquisition,
            "any_prior_bilateral_before_postopen_bout":bool(np.any(bilateral[:after_open])) if after_open is not None else None,
            "first_bilateral_bout_observed_with_close_after_open":scored_bout,
            "first_bilateral_sample_with_applied_close_after_open":reengaged,
            "left_first_high_sample_after_q2":first(left_high,start),
            "left_first_upcross_890mm_after_q2":first(upward_cross,start),
            "left_peak_after_q2_action":peak,"left_peak_rise_vs_action99_mm":float((zleft[peak]-zleft[99])*1000),
            "left_peak_after_raw_reopen_action":postopen_peak,
            "left_peak_rise_since_raw_reopen_mm":float((zleft[postopen_peak]-zleft[open_at])*1000) if open_at is not None else None,
            "left_first_upcross_890mm_after_postopen_bilateral_close":high_after,
            "right_high_bilateral_closed_at_left_cross":bool(right_kept[high_after]) if high_after is not None else None,
            "right_held_observations":int(sum(right_kept[start:])),
            "right_min_functional0_z_after_q2_mm":float(min(points[start:,1,2])*1000),
            "right_held_every_observed_action_after_q2":bool(np.all(right_kept[start:])),
            "right_held_every_observed_action_since_raw_open":bool(np.all(right_kept[open_at:])) if open_at is not None else None,
            "right_first_xy_and_z_goal_after_q2":first(right_xy & (points[:,1,2]>.89),start),
            "first_both_bottle_xyz_goals_after_q2":first(left_xy & right_xy & left_high & (points[:,1,2]>.89),start),
        }}


def measure(raw_files, geometry, cohort, location):
    ep,initial,states,actions,queries = load_frames(raw_files)
    raw,applied,count,table,finger,points,distance = physical_series(initial,states,actions,geometry)
    q2 = next((q for q in queries if q["chunk_index"]==2),None)
    result = characterize(raw,applied,count,table,finger,points,q2 is not None)
    rows = []
    if q2 is not None:
        for t in range(100,len(states)):
            v = [t,float(raw[t,0]),float(applied[t,0]),*finger[t].tolist(),*distance[t].tolist(),
                 int(count[t,0]),bool(table[t,0]),float(points[t,0,2]*1000),
                 float((points[t,0,0]+.06)*1000),float((points[t,0,1]+.105)*1000),
                 float(raw[t,1]),float(applied[t,1]),int(count[t,1]),bool(table[t,1]),float(points[t,1,2]*1000),
                 float((points[t,1,0]-.06)*1000),float((points[t,1,1]+.105)*1000)]
            rows.append([round(x,5) if isinstance(x,float) else x for x in v])
        result["q2_input"]["left_distance_geometry_mm"] = dict(zip(
            ("finger_link_origins_separation","link7_origin_to_live_marker","link8_origin_to_live_marker","tcp_to_live_marker"),
            distance[99].round(5).tolist()))
    return {**result,"cohort":cohort,"task":ep["task"],"seed":ep["actual_seed"],"episode_index":ep["episode_index"],
            "steps":ep["timesteps"],"official_success":ep["official_success"],"assets":ep["scene_parameters"],
            "termination_reason":json.loads(raw_files["atlas.json"])["termination_reason"], "source":location,
            "sha256":{k:sha(v) for k,v in raw_files.items()}, "series":rows,
            "q2_input_hashes":q2["input_sha256"] if q2 else None,
            "q2_noise_sha256":q2["noise"]["sha256"] if q2 else None}


def check_collection(receipt, rows, audit, verified):
    require(receipt["schema"]=="wsp-bottle-development-first-batch-v1" and receipt["task"]==collection.TASK
            and receipt["run_seed"]==collection.BLOCK and receipt["original_sha256"]==CHECKPOINT_SHA
            and receipt["official_setting"]=="demo_randomized" and receipt["first_candidate_seed"]==collection.FIRST_SEED
            and receipt["first_batch_target"]==collection.TARGET and receipt["saved_queries_if_issued"]==list(collection.QUERY_INDICES),
            "different collection target or model")
    require(receipt["scenes"]==rows and receipt["committed"]==len(rows) and
            (receipt["successes"],receipt["failures"])==(sum(r["official_success"] for r in rows),sum(not r["official_success"] for r in rows)),
            "collection outcomes differ from committed episodes")
    require(audit["run_seed"]==collection.BLOCK and audit["base_sha256"]==CHECKPOINT_SHA and
            [(r["actual_seed"],r["official_success"],r["episode_sha256"]) for r in audit["episodes"]] ==
            [(r["actual_seed"],r["official_success"],r["episode_sha256"]) for r in rows] and
            audit["verified_queries"]==len(verified)==receipt["audited_queries"],"native query audit differs from collection")
    require(receipt["complete"]==(receipt["status"]=="complete")
            and (not receipt["complete"] or len(rows)==collection.TARGET), "invalid completion claim")


def development(path, geometry):
    with capture_root(path) as work:
        task = collection.TASK
        run = work/task
        commits = collection.committed(run)
        require(commits,"no committed run34 case available to audit")
        native,verified = audit_capture.audit_development(work,[task],collection.BLOCK)
        require(read_object(work/"native_input_audit.json")==native,"saved and independently recomputed native audits differ")
        receipt = read_object(work/"collection_receipt.json")
        check_collection(receipt,commits,native,verified)
        require(path.is_dir() or receipt["complete"],"a published development archive must have its complete collection receipt")
        rows = []
        for ep_path in sorted((run/task/"rollouts").glob("*/episode.json")):
            files = {name:(ep_path.parent/name).read_bytes() for name in EVIDENCE_FILES}
            row = measure(files,geometry,"independent_run34",f"{path.name}/{ep_path.parent.relative_to(work)}")
            seed = row["seed"]
            require((row["q2_state"]!="no_q2")==((task,seed,2) in verified),"Q2 capture and rollout differ")
            require(row["assets"]=={"{A}":"001_bottle/base13","{B}":"001_bottle/base16"},"fixed bottle asset pair changed")
            rows.append(row)
        require(len(rows)==len(commits),"missing physical cases")
        info = {"publication_status":receipt["status"],"target":collection.TARGET,"committed":len(rows),
                "strictly_reaudited_query_inputs":len(verified),"native_input_audit_sha256":file_sha(work/"native_input_audit.json"),
                "collection_receipt_sha256":file_sha(work/"collection_receipt.json")}
        return rows,info


def observed(paths, geometry):
    # Reuse the existing official-baseline manifest, source and receipt checks.
    baseline = manipulation.report(paths)
    wanted = defaultdict(dict)
    for task in TASKS:
        for r in baseline["tasks"][task]["episodes"]:
            wanted[Path(r["source"])][PurePosixPath(r["episode_directory"])] = r
    rows = []
    for path,items in wanted.items():
        data = defaultdict(dict)
        servers,protocols = {},{}
        with tarfile.open(path,"r|*") as stream:
            for m in stream:
                if not m.isfile():
                    continue
                name=PurePosixPath(m.name)
                if name.parent in items and name.name in EVIDENCE_FILES:
                    data[name.parent][name.name]=stream.extractfile(m).read()
                elif len(name.parts)==3 and name.parts[0]=="runs" and name.parts[1] in TASKS:
                    if name.name=="server-source.json":
                        servers[name.parts[1]]=json.load(stream.extractfile(m))
                    elif name.name=="run.json":
                        protocols[name.parts[1]]=json.load(stream.extractfile(m))["protocol"]
        require(set(items)==set(data),"missing observed committed records")
        for where,raw in data.items():
            require({k:sha(v) for k,v in raw.items()}==items[where]["artifact_sha256"],"observed member changed")
            task=where.parts[1]
            src=servers[task]
            require(src["lingbot_commit"]==LINGBOT_REVISION and src["model_sha256"]==CHECKPOINT_SHA
                    and all(src.get(k)==v for k,v in protocols[task]["arm"].items()),"observed server receipt differs")
            rows.append(measure(raw,geometry,"observed_run31",f"{path.name}/{where}"))
    return sorted(rows,key=lambda r:(r["task"],r["seed"]))


def group_summary(rows):
    groups=defaultdict(list)
    for r in rows:
        groups[r["cohort"],r["task"]].append(r)
    output=[]
    for (cohort,task),items in sorted(groups.items()):
        for state in ("all","no_q2","empty_left","normal_hold","other"):
            selected=items if state=="all" else [r for r in items if r["q2_state"]==state]
            events=[r["events"] for r in selected if r["events"] is not None]
            output.append({"cohort":cohort,"task":task,"q2_state":state,"episodes":len(selected),
                "official_successes":sum(r["official_success"] for r in selected),
                "official_failures":sum(not r["official_success"] for r in selected),
                "episodes_with_post_q2_actions":len(events),
                "observed_new_raw_openings":sum(e["first_left_raw_reopen_after_earlier_applied_close"] is not None for e in events),
                "observed_postopen_new_bilateral_bouts":sum(e["left_new_bilateral_bout_after_open"] is not None for e in events),
                "observed_postopen_true_bilateral_recontacts":sum(e["left_true_bilateral_recontact_after_open"] is not None for e in events),
                "observed_left_upcrossings_after_postopen_closed_bilateral":sum(
                    e["left_first_upcross_890mm_after_postopen_bilateral_close"] is not None for e in events)})
    return output


def self_test():
    def test_case(n,has_q2=True):
        raw=np.zeros((n,2)); applied=raw.copy(); count=np.zeros((n,2),dtype=int); count[:,1]=2
        table=np.zeros((n,2),dtype=bool); table[:,0]=True
        joints=np.zeros((n,2)); points=np.zeros((n,2,3)); points[:,0,2]=.77; points[:,1,2]=.95
        return (raw,applied,count,table,joints,points,has_q2)
    no=characterize(*test_case(100,False))
    require(no["q2_state"]=="no_q2" and no["completed_action99_exists"] and no["events"] is None,"early termination")
    raw,applied,count,table,joints,points,_=test_case(112)
    raw[102:105,0]=1; applied[103:105,0]=1; count[106:,0]=2; points[108:,0,2]=.92
    result=characterize(raw,applied,count,table,joints,points,True)
    e=result["events"]
    require(result["q2_state"]=="empty_left" and e["first_left_raw_upcross_0p8"]==102 and
            e["first_applied_open_after_raw_upcross"]==103 and e["left_new_bilateral_bout_after_open"]==106 and
            e["any_prior_bilateral_before_postopen_bout"] is False and e["left_first_upcross_890mm_after_postopen_bilateral_close"]==108,
            "opening, first acquisition and height fixture")
    count[40:42,0]=2
    again = characterize(raw,applied,count,table,joints,points,True)["events"]
    require(again["any_prior_bilateral_before_postopen_bout"] and again["left_true_bilateral_recontact_after_open"]==106,
            "reacquisition history")
    count[99:,0]=2;table[99:,0]=False;points[99:,0,2]=.95
    hold=characterize(raw,applied,count,table,joints,points,True)
    require(hold["q2_state"]=="normal_hold" and hold["events"]["left_new_bilateral_bout_after_open"] is None,
            "continuing contact was mislabeled as a reacquisition")
    table[99,0]=True; require(characterize(raw,applied,count,table,joints,points,True)["q2_state"]=="other","other state")
    raw,applied,count,table,joints,points,_=test_case(112)
    raw[:]=.6; applied[:]=.6; raw[102:,0]=1
    event=characterize(raw,applied,count,table,joints,points,True)["events"]
    require(event["first_left_raw_upcross_0p8"]==102 and event["first_left_raw_reopen_after_earlier_applied_close"] is None,
            "opening without any earlier close is not reopening")
    # Test the publisher's directory layout and the audit/collection contract;
    # no simulator inputs, physical result, or real development receipt.
    with tempfile.TemporaryDirectory(prefix="wsp-bottle-synthetic-contract-") as tmp:
        tar_path=Path(tmp)/"fixture-only.tgz"
        marker=b'{"fixture_only":true}'
        with tarfile.open(tar_path,"w:gz") as bundle:
            for name in ("collection_receipt.json","native_input_audit.json",f"{collection.TASK}/run.json",
                         f"{collection.TASK}/{collection.TASK}/rollouts/fixture/episode.json"):
                member=tarfile.TarInfo(name)
                member.size=len(marker)
                bundle.addfile(member,io.BytesIO(marker))
        with capture_root(tar_path) as unpacked:
            require(read_object(unpacked/collection.TASK/collection.TASK/"rollouts/fixture/episode.json")["fixture_only"]
                    and read_object(unpacked/"native_input_audit.json")["fixture_only"],"collector archive layout")
    examples=[{"actual_seed":collection.FIRST_SEED,"official_success":False,"episode_sha256":"a"*64}]
    receipt={"schema":"wsp-bottle-development-first-batch-v1","status":"incomplete","complete":False,
             "task":collection.TASK,"original_sha256":CHECKPOINT_SHA,"run_seed":collection.BLOCK,
             "first_candidate_seed":collection.FIRST_SEED,"first_batch_target":collection.TARGET,
             "official_setting":"demo_randomized","saved_queries_if_issued":list(collection.QUERY_INDICES),
             "committed":1,"audited_queries":1,"successes":0,"failures":1,"scenes":examples,"fixture_only":True}
    fake={"base_sha256":CHECKPOINT_SHA,"run_seed":collection.BLOCK,"verified_queries":1,"episodes":examples,"fixture_only":True}
    check_collection(receipt,examples,fake,[None])
    for wrong in ({"run_seed":33},{"original_sha256":"b"*64},{"complete":True,"status":"complete"},{"audited_queries":2}):
        try:
            check_collection({**receipt,**wrong},examples,fake,[None])
        except ValueError:
            pass
        else:
            raise AssertionError("invalid synthetic collection was accepted")
    return {"status":"synthetic_timeline_and_archive_contract_checks_passed","real_development_episodes":0}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development",type=Path)
    parser.add_argument("--observed",nargs="+",type=Path)
    parser.add_argument("--urdf",type=Path)
    parser.add_argument("--self-test",action="store_true")
    parser.add_argument("--json",action="store_true",help="Include individual traces and event times")
    args=parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test()))
        return
    if args.urdf is None or not(args.development or args.observed):
        parser.error("supply --urdf and --development and/or --observed")
    geometry=jaw_geometry(args.urdf)
    cases=observed(args.observed,geometry) if args.observed else []
    development_audit=None
    if args.development:
        actual,development_audit=development(args.development,geometry)
        cases.extend(actual)
    report={"schema":SCHEMA,"source_sha256":file_sha(Path(__file__)),"urdf_sha256":fk.URDF_SHA256,
            "development_audit":development_audit,"groups":group_summary(cases)}
    if args.json:
        report.update(episodes=cases,post_q2_series_fields=SERIES_FIELDS,conventions={
            "q2":"Input to actually issued query 2 is the state after action 99. Follow-up begins with action 100.",
            "empty_left":"Both left finger joint positions within 1 mm of zero, applied left command <0.2, no left driven finger on bottle1, bottle1 on table, both right finger links on bottle2 and its functional point z>890 mm.",
            "normal_hold":"Both hands have bilateral assigned-object contact and applied commands <0.2; both functional points z>890 mm, and bottle1 has no reported table contact. This sampled physical proxy is independent of the official score.",
            "distance":"Finger joints and distances are in mm. Left link origins are derived from the pinned prismatic joints and recorded TCP. Their separation is a geometric proxy, not direct pad-surface clearance or a measurement from RGB pixels.",
            "events":"All times refer to executed action ends. Null event times indicate none observed up to termination, or an absent prerequisite. A raw upward crossing from <=0.8 to >0.8 is distinguished from a reopening following an earlier applied close <0.2. A post-reopen bilateral bout must start after opening. Prior bilateral history distinguishes first contact acquisition from reacquisition.",
            "outcome":"Reported bilateral contact and rising bottle height are physical observations. Official outcome is read independently from episode.json."})
    print(json.dumps(report,ensure_ascii=False,allow_nan=False,indent=2 if not args.json else None,
                     separators=None if not args.json else (",",":")))


if __name__=="__main__":
    main()
