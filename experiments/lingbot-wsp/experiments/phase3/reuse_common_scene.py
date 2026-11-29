"""Stage an exact paired retry from the later genuine expert acceptance receipt."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def stage(source, destination, task, variant):
    if (re.fullmatch(r"[a-z0-9_]+", task) is None or variant == "original"
            or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", variant) is None):
        raise ValueError("Use an official task name and a distinct edited variant")
    rejected = read(source / "paired_comparison.json.part")
    if (rejected["split"] != "dev" or rejected["episodes_per_task"] != 1
            or set(rejected["per_task"]) != {task} or rejected["mismatches"] != ["accepted_scene_seeds"]):
        raise ValueError("Expected two one-scene development arms differing only in expert acceptance")
    arms = {name: source / "dev" / name for name in ("original", variant)}
    episodes = {}
    for name, arm in arms.items():
        path, = (arm / task / "rollouts").glob("*/episode.json")
        episodes[name] = read(path)
    later = max(episodes, key=lambda name: episodes[name]["actual_seed"])
    other, = set(episodes) - {later}
    accepted = episodes[later]["actual_seed"]
    earlier = episodes[other]["actual_seed"]
    receipt = arms[later] / task / "resume.json"
    state = read(receipt)
    log = (arms[later] / "stages.jsonl").read_text(encoding="utf-8")
    audit = [json.loads(line) for line in log.splitlines() if line]
    if (state["episode_index"] != 0 or state["candidate_seed"] != accepted or accepted <= earlier
            or any(episode["requested_seed"] != state["requested_seed"] for episode in episodes.values())
            or not any(row["event"] == "expert_rejected" and row.get("seed") == earlier for row in audit)):
        raise ValueError("The saved expert receipt does not justify the shared-scene retry")

    if destination.exists():
        raise FileExistsError(destination)
    audit_dir = destination / "precheck"
    audit_dir.mkdir(parents=True)
    shutil.copytree(arms[later], destination / "dev" / later)
    new_arm = destination / "dev" / other / task
    new_arm.mkdir(parents=True)
    shutil.copyfile(receipt, new_arm / "resume.json")
    note = {"task": task, "retained_arm": later, "retry_arm": other, "accepted_candidate": accepted,
            "earlier_expert_rejection": earlier, "source_resume_sha256": hashlib.sha256(receipt.read_bytes()).hexdigest(),
            "source_stages_sha256": hashlib.sha256(log.encode()).hexdigest()}
    (audit_dir / "common_scene.json").write_text(json.dumps(note, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(note, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--variant", required=True)
    args = parser.parse_args()
    stage(args.source.resolve(), args.destination.resolve(), args.task, args.variant)


if __name__ == "__main__":
    main()
