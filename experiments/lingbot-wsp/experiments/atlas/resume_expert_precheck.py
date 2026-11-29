#!/usr/bin/env python3
"""Resume after an audited official expert-planning rejection, before policy execution."""

import argparse
import json
from pathlib import Path
import sys


WSP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WSP / "phase2"))
import paired_eval as paired


def rejected_pregrasp(row, task):
    if row.get("stage") != "expert_play" or row.get("actual_seed") is not None:
        return None
    traceback = row.get("traceback", "")
    target_unavailable = (row.get("error_type") == "AssertionError"
                          and row.get("message") == "target_pose cannot be None for move action."
                          and "RoboTwin/envs/utils/action.py" in traceback)
    if task == "put_bottles_dustbin" and "RoboTwin/envs/put_bottles_dustbin.py" in traceback:
        absent_grasp_actions = (row.get("error_type") == "IndexError"
                                and row.get("message") == "list index out of range"
                                and any(line in traceback for line in (
                                    "right_action[1][0].target_pose[2] += delta_dis",
                                    "left_action[1][0].target_pose[2] -= delta_dis",
                                )))
        absent_grasp_pose = (
            target_unavailable
            and "self.move(self.grasp_actor(bottle, arm_tag=arm_tag, pre_grasp_dis=0.1))" in traceback
        )
        if absent_grasp_actions or absent_grasp_pose:
            return "official_expert_dustbin_bottle_pregrasp_unavailable"
    if target_unavailable:
        return "official_expert_pregrasp_target_unavailable"
    if (task == "click_alarmclock" and row.get("error_type") == "TypeError"
            and row.get("message") == "'NoneType' object is not subscriptable"
            and "RoboTwin/envs/click_alarmclock.py" in traceback
            and "self.get_grasp_pose(self.alarm, pre_dis=0.1, contact_point_id=0, arm_tag=arm_tag)[:3]" in traceback):
        return "official_expert_alarmclock_contact_pose_unavailable"
    return None


def advance(run, task):
    ref = paired.load_phase1(WSP / "phase1/phase1_eval.py")
    with ref.run_lock(run):
        protocol = ref.read_json(run / "run.json")["protocol"]
        if (protocol.get("atlas_schema") != "lingbot-failure-atlas-run-v1"
                or protocol["tasks"] != [task] or protocol["arm"]["model_sha256"] != paired.SOURCE_SHA):
            raise ValueError("Resume requires a pinned official original Atlas run")
        cursor = run / task / "resume.json"
        log = run / "infra_errors.jsonl"
        if not (cursor.is_file() and log.is_file()):
            return False
        state = ref.read_json(cursor)
        index = state["episode_index"]
        seed = state["candidate_seed"]
        if index != sum(1 for _ in (run / task / "rollouts").glob("*/episode.json")):
            return False
        with log.open(encoding="utf-8") as stream:
            messages = [row for line in stream if (row := json.loads(line)).get("task") == task
                        and row.get("candidate_seed") == seed and row.get("episode_index") == index]
        recent = messages[-2:]
        if len({row["attempt_id"] for row in recent}) != 2:
            return False
        first, second = (rejected_pregrasp(row, task) for row in recent)
        if first is None or first != second:
            return False
        if seed + 1 - state["requested_seed"] >= 200:
            return False
        # The pinned RoboTwin evaluator advances this candidate before it calls set_instruction or policy inference.
        # Journal the evidence while retaining the original exception records and every scored episode.
        marker = f"{task}:{index}:{seed}:official_expert_pregrasp"
        stages = run / "stages.jsonl"
        with stages.open(encoding="utf-8") as stream:
            recorded = any(json.loads(line).get("recovery_marker") == marker for line in stream)
        if not recorded:
            ref.append_event(stages, "expert_rejected", task=task, seed=seed, episode_index=index,
                             reason=first, recovery_marker=marker,
                             verified_attempt_ids=[row["attempt_id"] for row in recent], next_candidate_seed=seed + 1)
        state["candidate_seed"] = seed + 1
        ref.atomic_json(cursor, state)
        print(f"{task} official expert rejected {seed}; resume at {seed + 1}", flush=True)
        return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--task", required=True)
    args = parser.parse_args()
    raise SystemExit(0 if advance(args.run_dir.resolve(), args.task) else 1)
