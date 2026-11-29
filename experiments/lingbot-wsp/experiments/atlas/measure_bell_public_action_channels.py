#!/usr/bin/env python3
"""Measure all action channels on matched public Bell policy requests."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import median
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase2"))

from audit_bell_validation_action_traces import compare, read_trials
from measure_original_atlas_throughput import PUBLIC_VALIDATION, PUBLIC_VALIDATION_DRIVE_PACKS, sha
from paired_eval import OUTCOMES
from summarize import require, write_report


CHANNELS = {"left_joints_rad":slice(0,6),"left_gripper_normalized":slice(6,7),
            "right_joints_rad":slice(7,13),"right_gripper_normalized":slice(13,14)}
CLOSED = 0.2


def matrices(a,b,steps,field):
    x,y = (np.asarray([rows[t][field] for t in steps],dtype=np.float64) for rows in (a,b))
    require(x.shape==y.shape==(len(steps),14) and np.isfinite(x).all() and np.isfinite(y).all(),
            "Invalid value or shape in archived 14-dimensional action")
    return x,y


def measure_chunk(a,b,q):
    steps = sorted(t for t in a.keys()&b.keys() if a[t]["chunk_index"]==b[t]["chunk_index"]==q)
    require(steps and steps[0]==50*q and steps==list(range(steps[0],steps[-1]+1)),"Matched action window is incomplete")
    ac,bc = matrices(a,b,steps,"action")
    ap,bp = matrices(a,b,steps,"state_after")
    aj,bj = matrices(a,b,steps,"actual_joint_state_after")
    changes = np.abs(bc-ac)
    physical = np.abs(bj-aj)
    report = {"query":q,"executed_steps_in_both":len(steps),"channels":{}}
    for name,selector in CHANNELS.items():
        delta = changes[:,selector]
        row = {"first_action_with_exact_recorded_difference":next((t for t,z in zip(steps,delta) if np.any(z>0)),None),
               "max_absolute_command_delta":float(delta.max()),
               "scalars_with_exact_recorded_difference":int(np.count_nonzero(delta)),
               "actions_with_exact_recorded_difference":int(np.count_nonzero(np.any(delta>0,axis=1)))}
        if name.endswith("joints_rad"):
            row["max_absolute_measured_joint_delta_rad"] = float(physical[:,selector].max())
        else:
            a_closed,b_closed = (matrix[:,selector]<CLOSED for matrix in (ap,bp))
            row["applied_closure_threshold_disagreement_actions"] = int(np.count_nonzero(a_closed!=b_closed))
        report["channels"][name] = row
    return report


def analyze(paths):
    digests = tuple(sha(p) for p in paths)
    require(digests in (PUBLIC_VALIDATION,PUBLIC_VALIDATION_DRIVE_PACKS),"Expected the verified public Bell archives")
    ledger,trials = read_trials(paths)
    cohorts = defaultdict(list)
    cases = []
    for row in ledger["scenes"]:
        checked = compare(row,trials)
        seed,side = row["seed"],row["arm"]
        transition = OUTCOMES[row["original_success"],row["candidate_success"]]
        a,b = (trials[role,seed] for role in ("original","candidate"))
        chunks = []
        for q in checked["identical_input_query_indices"]:
            chunk = measure_chunk(a[2],b[2],q)
            chunks.append(chunk)
            cohorts[side,transition,q].append(chunk)
        cases.append({"public_seed":seed,"active_hand":side,"official_paired_transition":transition,
                      "source_episode_sha256":a[1],"candidate_episode_sha256":b[1],"matched_queries":chunks})
    groups = []
    for (arm,outcome,q),rows in sorted(cohorts.items()):
        measures = {}
        for channel in CHANNELS:
            terms = [r["channels"][channel] for r in rows]
            deltas = [r["max_absolute_command_delta"] for r in terms]
            metric = {"cases_with_exact_recorded_command_difference":sum(v>0 for v in deltas),
                      "median_of_case_max_absolute_command_delta":median(deltas),
                      "largest_absolute_command_delta":max(deltas)}
            if channel.endswith("joints_rad"):
                actual = [r["max_absolute_measured_joint_delta_rad"] for r in terms]
                metric["median_of_case_max_measured_joint_delta_rad"] = median(actual)
            else:
                metric["cases_with_applied_closure_threshold_disagreement"] = sum(
                    r["applied_closure_threshold_disagreement_actions"]>0 for r in terms)
            measures[channel] = metric
        groups.append({"active_hand":arm,"official_paired_transition":outcome,"query":q,"matched_cases":len(rows),
                       "paired_actions":sum(r["executed_steps_in_both"] for r in rows),"channels":measures})
    return {"schema":"wsp-public-bell-matched-action-channels-v1","source_archive_sha256":digests,
            "candidate_sha256":ledger["candidate_sha256"],"public_paired_scenes":len(cases),
            "scope":"All recorded requests in the observed Bell validation archive with identical text, camera and state inputs and matching BF16 noise. Statistics use case-level maxima on each shared executed action prefix.",
            "closure_threshold":"Applied normalized gripper state_after value strictly below 0.2.",
            "measurement":"Recorded output differences are exact numerical comparisons of the archived values. Physical joint differences use actual_joint_state_after.",
            "grouped":groups,"cases":cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives",nargs="+",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    report = analyze(args.archives)
    write_report(report,args.output)
    print({"public_scene_pairs":report["public_paired_scenes"],"matched_query_groups":len(report["grouped"])})


if __name__=="__main__":
    main()
