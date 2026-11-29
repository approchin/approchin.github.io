#!/usr/bin/env python3
"""Collect a fresh original panel under a previously frozen Bell candidate."""

import json
from pathlib import Path
import subprocess
import sys

import audit_capture as audit
import replay_bell_q1_counterfactual as counterfactual
import run_alarmclock_edit_trial as shared
from summarize import read_object, require, write_report


RUN_SEED = 731
EPISODES = 12
TASK = "click_bell"
FROZEN_SHA = "586f6c67e5b6c29e6e4e30a34dc2fc8f2031dd29b801106f33231ba7c7a6cb17"


def collect(runtime, request_path, output, port):
    plan = read_object(request_path)
    require(plan["candidate_sha256"] == FROZEN_SHA and plan["task"] == TASK
            and plan["run_seed"] == RUN_SEED and plan["episodes"] == EPISODES,
            "Expected the frozen Bell candidate and the declared randomized follow-up panel")
    pilot = Path(plan["scored_pilot"])
    require(read_object(pilot/"quick_pair_summary.json")["candidate_sha256"] == FROZEN_SHA,
            "The completed pilot and follow-up plan refer to different weights")
    output.mkdir(parents=True, exist_ok=True)
    replay = output/"q1_counterfactual"
    if not replay.exists():
        try:
            results = counterfactual.replay(runtime,replay,pilot,port)
            print(json.dumps(results,ensure_ascii=False),flush=True)
        except Exception as error:
            # A transient replay error must not choose or replace randomized test cases.
            print(f"Q1 diagnostic did not complete ({type(error).__name__}); originals remain separately scoped.",flush=True)

    original = output/"original"/TASK
    extra = EPISODES-len(audit.episodes(original,TASK))
    require(extra >= 0,"The original panel exceeds the frozen sample count")
    if extra:
        script = Path(__file__).with_name("capture_specialty.py")
        subprocess.run([sys.executable,"-u",str(script),"--diagnostic-tag","bell_unit_frozen_731",
            "--diagnostic-run-seed",str(RUN_SEED),"--capture-chunk","0","--capture-chunk","1","--task",TASK,
            "--max-new",str(extra),"--port",str(port),"--lingbot-root",str(runtime/"lingbot-vla"),
            "--robotwin-root",str(runtime/"RoboTwin"),"--output-dir",str(original)],check=True)
    scored = audit.episodes(original,TASK)
    lo = (RUN_SEED+1)*100_000
    require(len(scored)==EPISODES and all(lo <= seed < lo+100_000 and episode["run_seed"]==RUN_SEED
            for seed,(_,episode) in scored.items()), "Original follow-up is incomplete or crosses its frozen seed block")
    rows = []
    for seed,(path,episode) in sorted(scored.items(),key=lambda pair:pair[1][1]["episode_index"]):
        rows.append({"seed":seed,"index":episode["episode_index"],"original_success":episode["official_success"],
                     "source_episode_sha256":shared.paired.hash_file(path)})
    result = {"schema":"wsp-frozen-bell-followup-original-v1","candidate_sha256":FROZEN_SHA,
              "task":TASK,"run_seed":RUN_SEED,"original_run":str(original),"cases":rows}
    write_report(result,output/"original_panel.json")
    print(json.dumps({"phase":"frozen_bell_original_panel_complete","episodes":len(rows),
                      "original_successes":sum(r["original_success"] for r in rows)},ensure_ascii=False),flush=True)
    return 0
