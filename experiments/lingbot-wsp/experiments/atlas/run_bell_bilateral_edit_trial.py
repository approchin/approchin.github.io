#!/usr/bin/env python3
"""Score both existing four-scene Bell panels sequentially on one candidate service."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from summarize import is_sha256, read_object, require, write_report


SCHEMA = "wsp-bell-bilateral-development-v1"
RUNNERS = {"right": ("run_bell_hover_edit_trial.py", "wsp-bell-hover-l4-weight-trial-v1"),
           "left": ("run_bell_left_edit_trial.py", "wsp-left-bell-four-scene-development-v1")}
SEEDS = {"right": {3200007, 3200016, 3200012, 3200017}, "left": {73200003, 73200004, 73200005, 73200002}}


def service(runtime):
    pid = int(os.environ.get("WSP_POLICY_PID") or (runtime/"failure_atlas/bottle_weight_candidate_server.pid").read_text().strip())
    fields = (Path("/proc")/str(pid)/"stat").read_text().rsplit(")", 1)[1].split()
    require(fields[0] != "Z", "The candidate server has exited")
    return {"pid": pid, "start_ticks": int(fields[19])}


def summary(args, returncodes):
    results, rows = {}, []
    for side, (_, schema) in RUNNERS.items():
        path = args.output_dir/side/"quick_pair_summary.json"
        if not path.is_file():
            results[side] = {"complete": False, "paired": 0, "planned": 4, "runner_exit": returncodes.get(side)}
            continue
        child = read_object(path)
        require((child["schema"], child["task"], child["variant"], child["candidate_sha256"])
                == (schema, "click_bell", args.variant, args.candidate_sha256), "Child result belongs to a different arm")
        require(len(child["requested_seeds"]) == 4 and set(child["requested_seeds"]) == SEEDS[side]
                and is_sha256(child["original_panel_sha256"]), "Unexpected Bell panel")
        by_seed = {r["seed"]:r for r in child["scenes"]}
        require(len(by_seed) == len(child["scenes"]) and set(by_seed) <= SEEDS[side], "Repeated or foreign Bell scene")
        done = [r for r in by_seed.values() if r["status"] == "paired"]
        groups = child["groups"]
        require(all(groups[name]["planned"] == 2 for name in ("target","protection"))
                and sum(groups[name]["paired"] for name in groups) == len(done)
                and child["complete"] == (len(done) == 4), "Inconsistent child pairing counts")
        results[side] = {"complete": child["complete"], "paired": len(done), "planned": 4,
                         "groups": groups, "repaired_of_2": child["repaired_of_2"], "retained_of_2": child["retained_of_2"],
                         "original_panel_sha256": child["original_panel_sha256"], "runner_exit": returncodes.get(side),
                         "summary_path": str(path.relative_to(args.output_dir)), "summary_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        rows.extend({"side": side, **r} for r in child["scenes"])
    complete = all(v["complete"] for v in results.values()) and all(returncodes.get(s) == 0 for s in RUNNERS)
    done = [r for r in rows if r["status"] == "paired"]
    repaired = sum(not r["original_success"] and r["candidate_success"] for r in done)
    retained = sum(r["original_success"] and r["candidate_success"] for r in done)
    regressed = sum(r["original_success"] and not r["candidate_success"] for r in done)
    return {"schema": SCHEMA, "task":"click_bell", "scope":"two existing development panels",
            "variant":args.variant, "candidate_sha256":args.candidate_sha256, "candidate_service":args.service,
            "planned":8, "paired":len(done), "complete":complete, "by_side":results,
            "original_successes_paired":retained+regressed, "candidate_successes_paired":retained+repaired,
            "repaired":repaired, "regressed":regressed, "repaired_of_4":repaired if complete else None,
            "retained_of_4":retained if complete else None, "scenes":rows,
            "unpaired":[r for r in rows if r["status"] != "paired"],
            "pending":sorted(set.union(*SEEDS.values())-{r["seed"] for r in rows})}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("runtime-root","output-dir","candidate-receipt"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--variant", required=True)
    p.add_argument("--candidate-sha256", required=True)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--server-ready-timeout", type=float, default=360.)
    p.add_argument("--lane-timeout", type=float, default=3600.)
    p.add_argument("--first-seed", type=int, choices=sorted(set.union(*SEEDS.values())))
    args = p.parse_args()
    if not (is_sha256(args.candidate_sha256) and args.variant != "original" and 0 < args.port < 65536
            and args.port != 8040 and args.lane_timeout > 0 and args.server_ready_timeout >= 0):
        p.error("Supply a verified candidate identity and a separate candidate port")
    args.runtime_root, args.output_dir = args.runtime_root.resolve(), args.output_dir.resolve()
    args.candidate_receipt = args.candidate_receipt.resolve(strict=True)
    from run_bottle_edit_trial import verify_candidate_receipt

    verify_candidate_receipt(args.candidate_receipt, args.candidate_sha256)
    args.service = service(args.runtime_root)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    target = args.output_dir/"quick_pair_summary.json"
    codes = {}
    with (args.output_dir/".bilateral.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if target.exists():
            old = read_object(target)
            require((old.get("schema"),old.get("variant"),old.get("candidate_sha256"))
                    == (SCHEMA,args.variant,args.candidate_sha256), "The bilateral output belongs to another trial")
        sides = sorted(RUNNERS, key=lambda side: args.first_seed is not None and args.first_seed not in SEEDS[side])
        for side in sides:
            require(service(args.runtime_root) == args.service, "The original warmed candidate service changed between panels")
            command = [sys.executable, "-u", str(Path(__file__).with_name(RUNNERS[side][0])),
                       "--runtime-root", str(args.runtime_root), "--output-dir", str(args.output_dir/side),
                       "--variant", args.variant, "--candidate-sha256", args.candidate_sha256,
                       "--candidate-receipt", str(args.candidate_receipt), "--port", str(args.port),
                       "--server-ready-timeout", str(args.server_ready_timeout), "--lane-timeout", str(args.lane_timeout)]
            if args.first_seed in SEEDS[side]:
                command.extend(("--first-seed", str(args.first_seed)))
            codes[side] = subprocess.run(command, check=False).returncode
            require(service(args.runtime_root) == args.service, "The candidate service changed during this panel")
            result = summary(args, codes)
            write_report(result, target)
            print(json.dumps({"completed_side":side,"paired":result["paired"],"complete":result["complete"]}), flush=True)
    return int(not result["complete"])


if __name__ == "__main__":
    raise SystemExit(main())
