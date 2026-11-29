#!/usr/bin/env python3
"""Extract development feedback for Astra from completed RoboTwin rollouts."""

import argparse
import json
from pathlib import Path
from statistics import median


def read(path):
    return json.loads(path.read_text())


def geometry_episode(run, path):
    episode = read(path)
    side = episode["scene_parameters"]["{a}"]
    grip_column = {"left": 6, "right": 13}[side]
    rows = [json.loads(line) for line in (run / episode["trajectory"]).read_text().splitlines()]
    actions = [row for row in rows if row["event"] == "executed_action"]
    closed = [row for row in actions if row["actual_joint_state_after"][grip_column] < 0.2]
    measured = [row["bell_geometry"] for row in closed if "bell_geometry" in row]
    contact = [row["closest_contact_minus_bell_top_m"] for row in measured
               if row["closest_contact_minus_bell_top_m"] is not None]
    last = [row["tcp_minus_bell_top_m"] for row in measured[-50:]]
    return {
        "scene": episode["actual_seed"], "arm": side, "asset": episode["scene_parameters"]["{A}"],
        "official_success": episode["official_success"], "steps": episode["timesteps"],
        "closed_samples": len(closed), "measured_closed_samples": len(measured),
        "closed_samples_with_bell_contact": len(contact),
        "min_closed_tcp_minus_bell_top_z_m": round(min(row["tcp_minus_bell_top_m"][2] for row in measured), 5)
                                            if measured else None,
        "last_50_closed_median_tcp_minus_top_xyz_m": [round(median(axis), 5) for axis in zip(*last)] if last else None,
        "nearest_closed_contact_minus_top_xyz_m": [round(value, 5) for value in min(
            contact, key=lambda row: max(abs(value) / tol for value, tol in zip(row, (0.025, 0.025, 0.03)))
        )] if contact else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run = args.run
    protocol = read(run / "run.json")["protocol"]
    scores = read(run / "summary.json")
    candidate = read(args.probe)
    if protocol.get("split") != "dev" or protocol.get("tasks") != ["click_bell"] or not scores["complete"]:
        raise ValueError("Only completed press-bell development rollouts can be sent to Astra")
    if candidate["protocol"] != "wsp-dev-fixed-noise-probe-v1" or candidate["original_sha256"] != protocol["base_sha256"]:
        raise ValueError("The replay and development rollouts must refer to the same checkpoint")
    if not candidate["all_original_actions_exact"] or not candidate["first_case_hook_output_exact"]:
        raise ValueError("Replay must reproduce the original recorded actions and preserve hook output")
    episodes = [geometry_episode(run, p) for p in sorted((run / "click_bell" / "rollouts").glob("*/episode.json"))]
    if len(episodes) != scores["scored"] or any(
        row["closed_samples"] and not row["measured_closed_samples"] for row in episodes
    ):
        raise ValueError("Required closed-gripper geometry is missing from the development panel")
    cases = set(row["scene"] for row in episodes)
    for row in candidate["observations"]:
        if row["scene_seed"] not in cases:
            raise ValueError("A fixed-frame probe did not identify a development scene")
    for contrast in candidate["contrasts"]:
        contrast["top_channels"] = {key: ranks[:3] for key, ranks in contrast["top_channels"].items()}
    observations = [{key: row[key] for key in ("scene_seed", "chunk_index", "phase", "arm", "asset",
                     "gripper_at_query", "geometry_at_query")} for row in candidate["observations"]]
    report = {
        "provenance": {"split": "development", "model_sha256": protocol["arm"]["model_sha256"],
                       "lingbot_git": protocol["lingbot_git"], "robotwin_git": protocol["robotwin_git"]},
        "development_scores": scores["tasks"]["click_bell"], "geometry_after_actions": episodes,
        "geometry_scope": "Post-action samples may miss short contacts inside a simulator step. TCP height is a geometric marker, not fingertip clearance.",
        "replayed_cases": observations,
        "fixed_input_probe": {key: candidate[key] for key in ("all_original_actions_exact", "first_case_hook_output_exact",
            "feature_sources", "feature_stats", "action_token_windows", "denoise_call_bands", "contrast_score", "contrasts")},
    }
    data = json.dumps(report, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"
    if len(data.encode()) > 18000:
        raise ValueError("The development summary needs a smaller number of ranked channels")
    args.output.write_text(data)
    print(f"Wrote {len(episodes)} development episodes and an exact replay digest to {args.output}")


if __name__ == "__main__":
    main()
