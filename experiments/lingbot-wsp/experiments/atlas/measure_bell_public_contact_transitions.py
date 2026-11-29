#!/usr/bin/env python3
"""Trace contact and observed press conditions in the 48 public Bell pairs."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path, PurePosixPath
from statistics import median
import sys
import tarfile
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase2"))

from audit_bell_validation_action_traces import compare, read_trials
from inspect_failure_candidates import EPS, analyze_physics, box_margin, difference, sha
from measure_original_atlas_throughput import PUBLIC_VALIDATION, PUBLIC_VALIDATION_DRIVE_PACKS
from paired_eval import OUTCOMES
from summarize import CHECKPOINT_SHA, read_object, require, write_report


TASK = "click_bell"
HALF_WIDTHS = (0.025,0.025,0.03)
CLOSED = 0.2
SCORER = {"envs/click_bell.py":"a0b7673e6ef842738999acbccaaa3d01f86d62a147bb8387cb92163218db48ac",
          "envs/_base_task.py":"448f7152b65cb9102217cf5463aa821d72810ca56f63d5a797ec7bd43e23e101",
          "envs/robot/robot.py":"3dcd80acc8cab489a4c5edb507cc460dab1724be0226b8d5c4c1b218dee605cb"}


def public_runs(paths, scratch):
    roots = {a:{} for a in ("original","candidate")}
    episode_files = {"episode.json","atlas.json","physics.jsonl.gz","keyframes.npz","trajectory.jsonl","video.mp4"}
    for i,path in enumerate(paths):
        with tarfile.open(path,"r|gz") as archive:
            for member in archive:
                name = PurePosixPath(member.name)
                if (not member.isfile() or name.is_absolute() or ".." in name.parts or name.parts[0] not in roots
                        or not (("rollouts" in name.parts and name.name in episode_files)
                                or name.name == "server-source.json")):
                    continue
                dest = scratch.joinpath(str(i),*name.parts)
                data = archive.extractfile(member).read()
                dest.parent.mkdir(parents=True,exist_ok=True)
                with dest.open("xb") as out:
                    out.write(data)
                if name.name == "episode.json":
                    ep = json.loads(data)
                    rows = roots[name.parts[0]]
                    require(ep["task"] == "click_bell" and ep["actual_seed"] not in rows, "Public Bell archive identity differs")
                    rows[ep["actual_seed"]] = (dest.parents[3],dest,ep)
    return roots


def stages(header, states, arm, actions):
    ref = header["task_reference"]
    require(ref["kind"]=="press" and ref["actor"]=="bell" and ref["contact_point_id"]==0
            and ref["closed_command_side"]==arm and tuple(ref["half_widths_m"])==HALF_WIDTHS,
            "Wrong scoring reference or commanded hand")
    body = header["actors"]["bell"]["body"]
    center = ref["center_world_m"]
    hands = {side:set(g["driven_contact_bodies"]+g["fixed_contact_bodies"]) for side,g in header["grippers"].items()}
    require(hands.keys()=={"left","right"} and all(hands.values()) and not (hands["left"]&hands["right"]),
            "Configured fingertips are ambiguous")
    links = {link:side for side,group in hands.items() for link in group}
    closed_commands, hits, active_hits, zone_hits, qualified = [],[],[],[],[]
    first_condition_sides = None
    boundary = []
    count_differences = 0
    box_differences = 0
    closed_index = 6 if arm=="left" else 13
    for step,state in enumerate(states):
        command = state["grippers"][arm]["command"]
        geometry = actions[step]["bell_geometry"]
        require(type(command) in (int,float) and math.isfinite(command)
                and abs(command-actions[step]["state_after"][closed_index])<=EPS,
                "Action and physics traces disagree on the applied gripper command")
        require(geometry["active_arm"]==arm and all(abs(a-b)<=EPS for a,b in zip(center,geometry["bell_top_world_m"])),
                "Action and physics traces disagree on the fixed Bell center")
        closed_commands.append(command)
        sides_seen, sides_in_box = set(),set()
        border = False
        counted = 0
        for row in state["contacts"]:
            if body not in row[:2] or row[2]<=0:
                continue
            fingertip = row[1] if row[0]==body else row[0]
            if fingertip not in links:
                continue
            require(len(row)==4 and row[3],"Fingertip contact positions were not archived")
            counted += len(row[3])
            side = links[fingertip]
            sides_seen.add(side)
            margin = max(box_margin(difference(point,center),HALF_WIDTHS) for point in row[3])
            if margin>EPS:
                sides_in_box.add(side)
            elif abs(margin)<=EPS:
                border = True
        if sides_seen:
            hits.append(step)
        if arm in sides_seen:
            active_hits.append(step)
        if sides_in_box:
            zone_hits.append(step)
            if command < CLOSED-EPS:
                if not qualified:
                    first_condition_sides = sorted(sides_in_box)
                qualified.append(step)
        if border or (sides_in_box and abs(command-CLOSED)<=EPS):
            boundary.append(step)
        count_differences += counted!=geometry["contact_points"]
        closest = geometry["closest_contact_minus_bell_top_m"]
        if not border:
            trace_inside = closest is not None and box_margin(closest,HALF_WIDTHS)>EPS
            box_differences += bool(sides_in_box)!=trace_inside
    return {"first_either_hand_contact_action":next(iter(hits),None),
            "first_active_hand_contact_action":next(iter(active_hits),None),
            "first_contact_inside_scoring_box_action":next(iter(zone_hits),None),
            "first_sampled_press_condition_action":next(iter(qualified),None),
            "first_press_condition_finger_sides":first_condition_sides,
            "sampled_contact_actions":len(hits),"sampled_press_condition_actions":len(qualified),
            "boundary_sample_actions":len(boundary),"contact_count_trace_disagreements":count_differences,
            "box_membership_trace_disagreements_outside_boundary":box_differences},closed_commands


def measure_branch(trial, archive, comparison, arm):
    _, ep_sha, commands, _ = trial
    _, path, ep = archive
    meta = read_object(path.with_name("atlas.json"))
    body = path.with_name("physics.jsonl.gz").read_bytes()
    require(sha(body)==comparison["physics_sha256"]==meta["telemetry"]["sha256"]
            and sha(path.read_bytes())==ep_sha and ep["scene_parameters"]["{a}"]==arm,"Source trajectory or physics differs")
    observed = analyze_physics(ep,meta,body,lambda a,b:stages(a,b,arm,commands))
    require(isinstance(observed,tuple),"Incomplete physical trace")
    result,grip = observed
    require(result["first_active_hand_contact_action"]==comparison["first_fingertip_contact_action"],
            "Recorded active-hand touch differs from the independent pair receipt")
    success = [step for step,row in sorted(commands.items()) if row["official_eval_success"]]
    require(success==([ep["timesteps"]-1] if ep["official_success"] else []),"Official score trace does not match committed outcome")
    result.update(official_score=ep["official_success"],first_official_success_action=next(iter(success),None),
                  executed_actions=ep["timesteps"],episode_sha256=ep_sha,physics_sha256=sha(body))
    return result,grip


def audited_scorer_roots(paths):
    checked = set()
    for i,path in enumerate(paths):
        with tarfile.open(path) as tape:
            for member in tape:
                name = PurePosixPath(member.name)
                if not member.isfile() or name.parts[0] not in ("original","candidate") or name.name!="run.json":
                    continue
                protocol = json.load(tape.extractfile(member))["protocol"]
                require(all(protocol["robotwin_file_sha256"][n]==digest for n,digest in SCORER.items()),
                        "Official recorder does not identify the pinned Bell scorer")
                checked.add(PurePosixPath(str(i))/name.parent)
    return checked


def analyze(archives):
    digests = tuple(sha(p.read_bytes()) for p in archives)
    require(digests in (PUBLIC_VALIDATION,PUBLIC_VALIDATION_DRIVE_PACKS),"Expected audited observed validation archives in order")
    summary,trials = read_trials(archives)
    verified_runs = audited_scorer_roots(archives)
    observations = []
    with TemporaryDirectory(prefix="wsp-public-bell-contact-") as scratch:
        tapes = public_runs(archives,Path(scratch))
        for pair in summary["scenes"]:
            comparison = compare(pair,trials)
            seed,arm = pair["seed"],pair["arm"]
            a,b = (tapes[k][seed] for k in ("original","candidate"))
            require(all(run.relative_to(scratch) in verified_runs for run,_,_ in (a,b)),"Missing pinned scoring protocol")
            model_a,model_b = (read_object(r[0]/"server-source.json") for r in (a,b))
            require(model_a["model_sha256"]==CHECKPOINT_SHA and model_b["model_sha256"]==summary["candidate_sha256"]
                    and model_a["gpu_uuid"]==model_b["gpu_uuid"] and model_a["policy_precision"]==model_b["policy_precision"]=="bfloat16"
                    and all(a[2][field]==b[2][field] for field in ("scene_parameters","instruction")),
                    "Original and candidate are not the same public scene and device")
            original,grip_a = measure_branch(trials["original",seed],a,pair["original_contact"],arm)
            candidate,grip_b = measure_branch(trials["candidate",seed],b,pair["candidate_contact"],arm)
            held = candidate["first_sampled_press_condition_action"]
            touched = candidate["first_either_hand_contact_action"]
            shifted = next((r["first_active_shift_step"] for r in comparison["identical_input_chunks"]
                            if r["first_active_shift_step"] is not None),None)
            row = {"seed":seed,"arm":arm,"asset":a[2]["scene_parameters"]["{A}"],"original":original,"candidate":candidate,
                   "transition":OUTCOMES[original["official_score"],candidate["official_score"]],
                   "first_changed_active_command_on_identical_input":shifted,
                   "matched_q1_input_and_noise":1 in pair["identical_input_query_indices"]}
            if held is not None and held<len(grip_a):
                row["gripper_commands_at_candidate_first_sampled_press_action"] = [grip_a[held],grip_b[held]]
            if shifted is not None and touched is not None:
                row["observed_identical_input_command_change_preceded_either_hand_touch"] = shifted<touched
            observations.append(row)

    groups = defaultdict(list)
    for row in observations:
        groups[row["arm"],row["transition"]].append(row)
    effects = []
    for (side,outcome),cases in sorted(groups.items()):
        rates = {}
        for role in ("original","candidate"):
            rows = [p[role] for p in cases]
            gates = [r["first_sampled_press_condition_action"] for r in rows if r["first_sampled_press_condition_action"] is not None]
            rates[role] = {"official_passes":sum(r["official_score"] for r in rows),
                           "either_hand_contacts":sum(r["first_either_hand_contact_action"] is not None for r in rows),
                           "inside_scoring_box_contacts":sum(r["first_contact_inside_scoring_box_action"] is not None for r in rows),
                           "sampled_press_condition":len(gates),
                           "first_press_condition_by_query":dict(Counter(t//50 for t in gates)),
                           "median_first_press_condition_action":median(gates) if gates else None,
                           "sampled_press_condition_at_first_scored_success":sum(r["official_score"] and
                               r["first_sampled_press_condition_action"]==r["first_official_success_action"] for r in rows),
                           "boundary_samples":sum(r["boundary_sample_actions"] for r in rows),
                           "contact_count_trace_disagreements":sum(r["contact_count_trace_disagreements"] for r in rows),
                           "box_membership_trace_disagreements_outside_boundary":sum(
                               r["box_membership_trace_disagreements_outside_boundary"] for r in rows)}
        effects.append({"arm":side,"transition":outcome,"scenes":len(cases),**rates,
                        "both_commands_closed_at_candidate_first_sampled_press_action":sum(
                            all(v<CLOSED-EPS for v in r["gripper_commands_at_candidate_first_sampled_press_action"])
                            for r in cases if "gripper_commands_at_candidate_first_sampled_press_action" in r),
                        "pairs_with_sampled_press_reference_on_both_commands":sum(
                            "gripper_commands_at_candidate_first_sampled_press_action" in r for r in cases)})
    return {"schema":"wsp-bell-public-observed-contact-transitions-v1","source_archive_sha256":digests,
            "candidate_sha256":summary["candidate_sha256"],"official_scorer_file_sha256":SCORER,
            "scope":"48 observed public validation pairs. Contact points are recorded at action ends, with the prescribed hand's command below 0.2 and a configured finger of either hand inside the official XY±25 mm/Z±30 mm box. The official success latch can occur during an internal physics step.",
            "grouped":effects,"pairs":observations}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives",nargs="+",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    result = analyze(args.archives)
    write_report(result,args.output)
    print({"verified_pairs":len(result["pairs"]),"group_summaries":len(result["grouped"])})


if __name__ == "__main__":
    main()
