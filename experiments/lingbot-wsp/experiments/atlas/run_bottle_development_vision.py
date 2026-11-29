#!/usr/bin/env python3
"""Acquire independent original Q2 activations after the run34 physical evidence."""

import argparse
from collections import Counter
from pathlib import Path
import subprocess
import sys
import tarfile
import time

import numpy as np

from collect_bottle_development import BLOCK, TASK, TARGET, WORKDIR
from summarize import read_object, require, write_report


HERE = Path(__file__).resolve().parent


def same_state_groups(report, capture):
    groups = Counter()
    candidates = []
    for row in report["episodes"]:
        if row["q2_state"] == "no_q2":
            continue
        if row["q2_state"] == "empty_left" and not row["official_success"]:
            role = "empty_failure"
        elif row["q2_state"] == "empty_left" and row["official_success"]:
            role = "empty_success"
        elif row["q2_state"] == "normal_hold" and row["official_success"]:
            role = "hold_success"
        else:
            continue
        seed = row["seed"]
        path, = (capture / row["task"] / row["task"] / "rollouts").glob(f"*_seed{seed}_*/observations/chunk_002.npz")
        with np.load(path, allow_pickle=False) as packet:
            command = float(packet["state"][6])
        require(np.isfinite(command) and abs(command - row["q2_input"]["left_applied_grip"]) < 1e-5,
                f"Native Q2 command differs from the recorded physical state at {seed}")
        key = (row["task"], row["assets"]["{A}"], row["assets"]["{B}"], command)
        groups[(key, role)] += 1
        events = row["events"]
        recovered = (role == "empty_success" and events["first_left_raw_reopen_after_earlier_applied_close"] is not None
                     and events["left_first_upcross_890mm_after_postopen_bilateral_close"] is not None
                     and events["right_high_bilateral_closed_at_left_cross"] is True)
        candidates.append({"task": key[0], "asset_pair": key[1:3], "left_gripper_input": command,
                           "seed": seed, "physical_role": role, "observed_recovery_sequence": recovered})
    supported = [row for row in candidates
                 if (row["physical_role"] == "empty_failure" or row["observed_recovery_sequence"])
                 and groups[((row["task"], *row["asset_pair"], row["left_gripper_input"]), "hold_success")]]
    return candidates, supported


def await_screen(atlas, deadline):
    screen = atlas / "export" / "lingbot_pick_dual_bottles_run34_0016_physical_screen.json"
    while not screen.is_file():
        marker = atlas / WORKDIR / "physical_screen.pid"
        require(marker.is_file(), "The Development physical screen has not been registered")
        process = Path("/proc") / marker.read_text().strip() / "stat"
        try:
            running = process.read_text().rsplit(")", 1)[1].split()[0] != "Z"
        except FileNotFoundError:
            running = False
        require(running, "The Development physical screen stopped before writing its report")
        if time.monotonic() >= deadline:
            raise TimeoutError("The Development physical screen is still active")
        time.sleep(15)
    return screen


def run(runtime, wait_seconds):
    atlas = runtime / "failure_atlas"
    screen = await_screen(atlas, time.monotonic() + wait_seconds)
    report = read_object(screen)
    provenance = report["development_audit"]
    require(report["schema"] == "wsp-original-bottle-q2-physical-screen-v1"
            and provenance["publication_status"] == "complete" and provenance["committed"] == TARGET
            and len(report["episodes"]) == TARGET and all(r["task"] == TASK for r in report["episodes"]),
            "Expected the complete independent fixed-bottle physical screen")
    capture = atlas / WORKDIR
    candidates, eligible = same_state_groups(report, capture)
    out = atlas / "bottle_development_run34_vision"
    out.mkdir(exist_ok=False)
    write_report({"schema": "wsp-bottle-development-q2-vision-gate-v1",
                  "gate": "capture_original_activations" if eligible else "no_matched_target_in_this_batch",
                  "q2_cases": candidates, "eligibility_seeds": [row["seed"] for row in eligible]},
                 out / "gate.json")
    if not eligible:
        print("Independent Development contains no same-command Q2 empty-failure or observed recovery with a hold control")
        return

    probe = out / "probe"
    subprocess.run([sys.executable, str(HERE / "probe_bottle_vision.py"),
                    "--development-run-seed", str(BLOCK), "--task", TASK, "--capture", str(capture),
                    "--lingbot-root", str(runtime / "lingbot-vla"), "--checkpoint", str(runtime / "model"),
                    "--output", str(probe)], check=True)
    subprocess.run([sys.executable, str(HERE / "compare_bottle_vision_development.py"),
                    "--observed-physical", str(atlas / "bottle_q2_analysis/bottle_phase_0462_evidence.json"),
                    "--observed-probe", str(atlas / "bottle_observed_seed_visual_tokens"),
                    "--observed-capture", str(atlas / "bottle_observed_seed_replays"),
                    "--development-screen", str(screen), "--development-probe", str(probe),
                    "--development-capture", str(capture), "--output", str(out / "independent_contrast.json")],
                   check=True)
    archive = atlas / "export/lingbot_bottle_run34_q2_activation_and_transfer_0016.tgz"
    partial = archive.with_suffix(".partial")
    require(not archive.exists() and not partial.exists(), "Preserve the earlier activation archive")
    with tarfile.open(partial, "x:gz") as bundle:
        bundle.add(out, arcname=out.name)
        bundle.add(screen, arcname=screen.name)
    partial.replace(archive)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-root", type=Path, required=True)
    parser.add_argument("--wait-seconds", type=int, default=3000)
    args = parser.parse_args()
    if args.wait_seconds <= 0:
        parser.error("--wait-seconds must be positive")
    run(args.runtime_root.resolve(), args.wait_seconds)
