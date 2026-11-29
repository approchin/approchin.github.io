#!/usr/bin/env python3
"""Collect the fixed eight-case Development pilot without holding the Atlas writer."""

import argparse
import json
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

from resume_expert_precheck import advance
from summarize import write_report


TASK, TARGET, BLOCK = "open_microwave", 8, 33


def collect(runtime, resume=False):
    atlas = runtime / "failure_atlas"
    pilot = atlas / "microwave_development"
    run = pilot / TASK
    rollouts = run / TASK / "rollouts"
    original_archive = atlas / "export/lingbot_microwave_development_pilot.tgz"
    receipt_name = "continuation_receipt.json" if resume else "collection_receipt.json"
    log_name = "continuation.log" if resume else "benchmark.log"
    target = original_archive.with_stem(original_archive.stem + "_continued") if resume else original_archive
    if resume:
        prior = json.loads((pilot / "collection_receipt.json").read_text())
        if (not original_archive.is_file() or prior["complete"] or prior["requested"] != TARGET
                or prior["committed"] != len(list(rollouts.glob("*/episode.json"))) or (pilot / log_name).exists()):
            raise ValueError("Continue only the preserved partial pilot at its committed cursor")
    else:
        pilot.mkdir(exist_ok=False)
    (pilot / "benchmark.pid").write_text(f"{os.getpid()}\n")
    command = [sys.executable, "-u", str(Path(__file__).with_name("capture_specialty.py")),
               "--lingbot-root", str(runtime / "lingbot-vla"), "--robotwin-root", str(runtime / "RoboTwin"),
               "--output-dir", str(run), "--task", TASK, "--diagnostic-run-seed", str(BLOCK),
               "--diagnostic-tag", "low_angle_lost_traction_development"]
    for query in (0, 1, 2, 3, 4, 10, 11, 13, 14):
        command.extend(("--capture-chunk", str(query)))
    events, deadline = [], time.monotonic() + 3600
    while time.monotonic() < deadline:
        before = len(list(rollouts.glob("*/episode.json")))
        if before >= TARGET:
            break
        # Keep both official attempts attached to the same uncommitted cursor.
        with (pilot / log_name).open("ab") as log:
            rc = subprocess.run([*command, "--max-new", "1"], stdout=log, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL).returncode
        after = len(list(rollouts.glob("*/episode.json")))
        event = {"before": before, "after": after, "returncode": rc, "verified_expert_rejection_advanced": False}
        events.append(event)
        if rc and after < TARGET and (run / "run.json").is_file():
            event["verified_expert_rejection_advanced"] = advance(run, TASK)
        if rc == 0 and after == before + 1:
            continue
        if not event["verified_expert_rejection_advanced"]:
            break
    committed = len(list(rollouts.glob("*/episode.json")))
    write_report({"schema": "wsp-microwave-pilot-collection-v1", "run_seed": BLOCK, "requested": TARGET,
                  "committed": committed, "complete": committed == TARGET, "attempts": events},
                 pilot / receipt_name)
    if (run / "run.json").is_file():
        temp = target.with_suffix(".part")
        if target.exists() or temp.exists():
            raise FileExistsError("Retain the previous Development archive")
        with tarfile.open(temp, "x:gz", compresslevel=3) as archive:
            archive.add(run, arcname=TASK)
            logs = [receipt_name, log_name]
            if resume:
                logs += ["collection_receipt.json", "benchmark.log"]
            for filename in logs:
                archive.add(pilot / filename, arcname=filename)
        temp.replace(target)
    print("Microwave pilot committed", committed, "of", TARGET, flush=True)
    return int(committed != TARGET)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runtime-root", type=Path, required=True)
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    raise SystemExit(collect(args.runtime_root.resolve(), resume=args.resume))
