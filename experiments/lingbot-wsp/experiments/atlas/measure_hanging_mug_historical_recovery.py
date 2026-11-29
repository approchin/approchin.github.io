#!/usr/bin/env python3
"""Recompute the historical Clean hanging-mug pairs and inspect the rescued trace."""

import argparse
from collections import Counter
from contextlib import redirect_stdout
import io
import json
import math
from pathlib import Path, PurePosixPath
import sys
import tarfile
from tempfile import TemporaryDirectory

from summarize import require, read_object, write_report

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase2"))
from paired_eval import compare, exact_mcnemar, hash_file, OUTCOMES


TASK = "hanging_mug"
PILOT_V2 = "a100_pilot_results/hanging_mug_pair.tgz"
PILOT_V3 = "v3_compute_bridge/hanging_mug_v3_pair.tgz"
SCREEN_V2 = "a100_pilot_results/official50_seed1/hanging_mug_pair.tgz"
SCREEN_V3 = "a100_pilot_results/v3_official50_seed1/hanging_mug_pair.tgz"
SCREEN_V4 = "v4_verified_pairs/repair/hanging_mug.tgz"
PAIRS = (
    ("V2", "astra_v2", PILOT_V2, PILOT_V2, "a100_pilot_results/hanging_mug.json"),
    ("V3", "astra_v3", PILOT_V3, PILOT_V3, "v3_compute_bridge/hanging_mug_v3_paired.json"),
    ("V2", "astra_v2", SCREEN_V2, SCREEN_V2, "a100_pilot_results/official50_seed1/hanging_mug.json"),
    ("V3", "astra_v3", SCREEN_V2, SCREEN_V3, "a100_pilot_results/v3_official50_seed1/hanging_mug.json"),
    ("V4", "projection_repair_v4", SCREEN_V2, SCREEN_V4, "v4_verified_pairs/repair/hanging_mug.json"),
)
RUN_FILES = {"run.json", "summary.json", "stages.jsonl", "server-source.json"}
EPISODE_FILES = {"episode.json", "trajectory.jsonl"}
Q5_START = 250
RECOVERED_SEED = 100001


def unpack_records(source, destination):
    with tarfile.open(source, "r:gz") as archive:
        for member in archive:
            parts = PurePosixPath(member.name).parts
            if not member.isfile() or len(parts) not in (3, 6) or parts[0] != "dev":
                continue
            require(".." not in parts, "Bad archive member")
            if len(parts) == 3 and parts[-1] in RUN_FILES or (
                len(parts) == 6 and parts[2:4] == (TASK, "rollouts") and parts[-1] in EPISODE_FILES
            ):
                target = destination.joinpath(*parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                require(not target.exists(), "Duplicate archive member")
                target.write_bytes(archive.extractfile(member).read())
    return destination / "dev"


def verified_pair(original, edited, expected):
    output = io.StringIO()
    with redirect_stdout(output):
        status = compare(argparse.Namespace(original=original, edited=edited, require_all=False))
    result = json.loads(output.getvalue())
    require(status == 0 and result == expected and result["pairs_on_different_physical_gpu"] == 0,
            f"Could not reproduce historical pair {edited}")
    for branch in (original, edited):
        protocol = read_object(branch / "run.json")["protocol"]
        require(protocol["tasks"] == [TASK] and protocol["split"] == "dev"
                and protocol["task_setting"] == "demo_clean" and protocol["instruction_type"] == "unseen",
                "Unexpected historical development protocol")
    return result


def episode_events(root, seed):
    path, = (root / TASK / "rollouts").glob(f"*_seed{seed}_*/episode.json")
    episode = read_object(path)
    with (root / episode["trajectory"]).open() as stream:
        events = list(map(json.loads, stream))
    actions = [row for row in events if row["event"] == "executed_action"]
    queries = [row for row in events if row["event"] == "paired_query"]
    require([row["timestep"] for row in actions] == list(range(episode["timesteps"])), "Incomplete action trace")
    require(episode["official_success"] == actions[-1]["official_eval_success"], "Terminal outcome differs")
    return episode, queries, actions


def recorded_geometry(row):
    entry = row["task_probe_signals"]
    dx, dy, _ = entry["mug_minus_rack_midpoint_m"]
    mug = entry["mug_function0_world_m"]
    rack = entry["rack_midpoint_world_m"]
    gripper = row["state_after"][13]
    xy_ok = abs(dx) < 0.02 and abs(dy) < 0.02
    require(all(math.isclose(a - b, c, abs_tol=1e-8) for a, b, c in
                zip(mug, rack, entry["mug_minus_rack_midpoint_m"])) and xy_ok == entry["xy_inside_2cm_each_axis"],
            "Inconsistent geometry telemetry")
    return {
        "action": row["timestep"], "mug_dx_mm": 1000 * dx, "mug_dy_mm": 1000 * dy,
        "mug_z_mm": 1000 * mug[2], "right_gripper_state": gripper,
        "right_gripper_open_probe": entry["right_gripper_open"],
        "rack_contact_points": entry["mug_contact_points"]["rack"],
        "table_contact_points": entry["mug_contact_points"]["table"],
        "xyz_gate": xy_ok and mug[2] > 0.86, "official_success": row["official_eval_success"],
    }


def rescue_timeline(actions):
    timeline = [recorded_geometry(row) for row in actions]
    late = timeline[Q5_START:]
    opened = next((row for row in late if row["right_gripper_state"] > 0.2), None)
    full_open = next((row for row in late if row["right_gripper_open_probe"]), None)
    positioned = next((row for row in late if row["xyz_gate"]), None)
    touched = next((row for row in late if row["rack_contact_points"] > 0), None)
    geometry_and_open = [row["action"] for row in timeline if row["xyz_gate"] and row["right_gripper_open_probe"]]
    require(geometry_and_open == [row["action"] for row in timeline if row["official_success"]],
            "Recorded geometry/open check does not match the official trace")
    return {"q5_input": timeline[Q5_START - 1], "q5_end": timeline[Q5_START + 49],
            "first_opening_after_q5_start": opened, "first_full_open_after_q5_start": full_open,
            "first_geometry_in_gate_after_q5_start": positioned, "first_rack_contact_after_q5_start": touched,
            "terminal": timeline[-1]}


def pilot_details(archives):
    old = (archives[PILOT_V2] / "original", archives[PILOT_V3] / "original")
    repeated = [episode_events(root, RECOVERED_SEED) for root in old]
    _, q_orig, original = repeated[0]
    _, q_repeat, original_repeat = repeated[1]
    query_fields = ("chunk_index", "timestep", "input_sha256", "noise")
    action_fields = ("timestep", "action", "state_after", "task_probe_signals", "official_eval_success")
    require(len(original) == len(original_repeat) and len(q_orig) == len(q_repeat)
            and all(all(a[k] == b[k] for k in action_fields) for a, b in zip(original, original_repeat))
            and all(all(a[k] == b[k] for k in query_fields) for a, b in zip(q_orig, q_repeat)),
            "Original recorded trace differs between archived pilots")
    result = {"seed": RECOVERED_SEED, "original_recorded_rollouts_match": True,
              "original": rescue_timeline(original)}
    for label, key, branch in (("V2", PILOT_V2, "astra_v2"), ("V3", PILOT_V3, "astra_v3")):
        _, queries, actions = episode_events(archives[key] / branch, RECOVERED_SEED)
        result[label] = rescue_timeline(actions)
        result[label]["same_observation_at_q5"] = queries[5]["input_sha256"] == q_orig[5]["input_sha256"]
        result[label]["same_noise_at_q5"] = queries[5]["noise"] == q_orig[5]["noise"]
    return result


def combine_pairs(archives, source_root):
    rows = {}
    for label, branch, base, edit, receipt in PAIRS:
        pair = verified_pair(archives[base] / "original", archives[edit] / branch, read_object(source_root / receipt))
        combined = rows.setdefault(label, {"edited_sha256": pair["edited_sha256"], "scenes": []})
        require(combined["edited_sha256"] == pair["edited_sha256"], "Candidate changed across cohorts")
        combined["scenes"].extend(pair["scenes"])
    for entry in rows.values():
        scenes = entry["scenes"]
        require(len({row["seed"] for row in scenes}) == len(scenes), "Duplicated scene within candidate")
        counts = Counter(row["paired_outcome"] for row in scenes)
        entry.update(original_successes=sum(row["original"] for row in scenes),
                     edited_successes=sum(row["edited"] for row in scenes), paired_scenes=len(scenes),
                     paired_counts={key: counts[key] for key in OUTCOMES.values()},
                     exploratory_exact_mcnemar_p=exact_mcnemar(counts))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument("--provenance", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    expected = read_object(args.provenance)["source_archive_sha256"]
    names = [PILOT_V2, PILOT_V3, SCREEN_V2, SCREEN_V3, SCREEN_V4]
    sha = {name: hash_file(args.archive_root / name) for name in names}
    require(all(expected[name] == value for name, value in sha.items()), "Historical source archive changed")
    with TemporaryDirectory(prefix="wsp-clean-mug-") as folder:
        archives = {name: unpack_records(args.archive_root / name, Path(folder) / str(i))
                    for i, name in enumerate(names)}
        rows = combine_pairs(archives, args.archive_root)
        details = pilot_details(archives)
    write_report({
        "schema": "wsp-hanging-mug-historical-recovery-v1",
        "scope": "Archived Clean development, including the screening scene. No randomized outcomes in this report.",
        "source_archive_sha256": sha, "provenance_file_sha256": hash_file(args.provenance),
        "candidates": rows, "pilot_rescue_timeline": details,
        "telemetry_scope": "Recorded contacts are point counts. The screening comparison has no object probe timeline.",
    }, args.output)


if __name__ == "__main__":
    main()
