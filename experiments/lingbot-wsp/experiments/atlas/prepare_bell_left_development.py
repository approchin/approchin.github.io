#!/usr/bin/env python3
"""Reuse scored original Bell inputs to select left-arm Q2 and protected contexts."""

import argparse
from pathlib import Path

from measure_bell_hover import measure_episode
import run_bell_left_edit_trial as trial
from summarize import read_object, require, write_report


def prepare(atlas, output):
    original = atlas / "bell_frozen_l4_followup_731"
    discovery = atlas / "bell_left_l4_discovery"
    cases, gpu, panel, panel_sha = trial.sources(original, discovery / "selection.json")
    task = trial.frozen.TASK
    paths = trial.frozen.audit.episodes(original / "original" / task, task)
    late_rows = {row["seed"]: row for row in read_object(discovery / "capture_summary.json")["records"]}
    queries, geometry = [], []
    for pair in panel["matched_pairs"]:
        for seed, key in ((pair["target"], "target"), (pair["control"], "control")):
            if key == "target":
                row = late_rows[seed]
                require(row["status"] == "captured" and row["matching_archived_queries"] == [0,1,2],
                        "Original left Bell Q2 was not recovered exactly")
                role, chunk = row["role"], 2
            else:
                role, chunk = "left_bell_normal_press", 1
            queries.extend([{"task":task,"seed":seed,"chunk":0,"role":"left_bell_approach_protection"},
                            {"task":task,"seed":seed,"chunk":chunk,"role":role}])
            geometry.append(measure_episode(paths[seed][0].parent, cases[seed][0], role))

    protection = {
        "bell_hover_l4_original": (None, "right_bell_press_protection"),
        "alarmclock_q2_l4_capture": ({3300002,3300014}, "other_task_late_protection"),
        "alarmclock_q2_l4_cross_task_scored": (None, "other_task_late_protection"),
    }
    for name, (selected, role) in protection.items():
        rows = read_object(atlas / name / "capture_summary.json")["records"]
        found = [r for r in rows if r["status"] == "captured" and (selected is None or r["seed"] in selected)]
        require(found, f"Missing original protection records from {name}")
        queries.extend({"task":r["task"],"seed":r["seed"],"chunk":r["chunk"],"role":role,"capture_role":r["role"]}
                       for r in found)
    output.mkdir(parents=True, exist_ok=True)
    write_report({"prefix_capture":str(discovery),"frozen_bell_original_panel":str(original),
                  "extra_prefix_captures":[str(atlas/name) for name in protection],
                  "historical_development":str(atlas/"alarmclock_development"),"original_panels":[],"queries":queries},
                 output/"probe_selection.json")
    write_report({"schema":"wsp-scored-original-bell-hover-v1","scope":"observed left-hand development",
                  "gpu_uuid":gpu,"panel_sha256":panel_sha,"episodes":geometry}, output/"hover_telemetry_report.json")
    print(f"Selected {len(queries)} original queries for {len(cases)} scored Bell scenes and protections.",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atlas",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    prepare(args.atlas,args.output)
