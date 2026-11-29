#!/usr/bin/env python3
"""Derive the 24 public hanging_mug cases from their five verified Atlas increments."""

import argparse
import hashlib
from collections import Counter, defaultdict
import json
from pathlib import Path, PurePosixPath
import sys
import tarfile

import numpy as np

import inspect_failure_candidates as archive
from summarize import digest_json


TASK = "hanging_mug"
ATLAS_HEAD = "a0b368225f5b7480eaee99df6632516ff81fad98c1cda906df9509432e0ac8b0"
INCREMENTS = (
    "lingbot_atlas_observational_tranche_02.tgz",
    "lingbot_atlas_observed_checkpoint_20261127T200829Z.tgz",
    "lingbot_atlas_observed_checkpoint_20261128T002440Z.tgz",
    "lingbot_atlas_observed_checkpoint_20261128T065504Z.tgz",
    "lingbot_atlas_observed_checkpoint_20261128T130938Z.tgz",
)
FILES = {"episode.json", "atlas.json", "physics.jsonl.gz", "trajectory.jsonl"}
KEY_SEEDS = {3200024, 3200030, 3200007}
TRACE_COLUMNS = ["action", "mug_dx_mm", "mug_dy_mm", "mug_z_mm", "right_gripper_command", "right_finger_touch",
                 "right_multifinger_hold", "rack_touch", "table_touch"]


def round_mm(value):
    return round(float(value), 4)


def stages(initial, states, seed):
    prior = archive.mug(initial, states)
    times = np.arange(len(states))
    geometry = [state["hanging_mug"] for state in states]
    offset = 1000 * np.asarray([g["mug_minus_rack_midpoint_m"][:2] for g in geometry])
    z = 1000 * np.asarray([g["mug_point_world_m"][2] for g in geometry])
    right = np.asarray([s["grippers"]["right"]["command"] for s in states])
    left = np.asarray([s["grippers"]["left"]["command"] for s in states])
    archive.check(all(np.isfinite(v).all() for v in (offset, z, right, left)), "Geometry or gripper samples missing")
    archive.check(all(isinstance(s["contacts"], list) for s in states), "Contact samples missing")
    fingers = set(initial["grippers"]["right"]["driven_contact_bodies"] + initial["grippers"]["right"]["fixed_contact_bodies"])
    tables = {body for body in initial["scene_rigid_entities"] if body.rsplit("/", 1)[-1] == "table"}
    archive.check(fingers and tables, "Right-finger or table labels missing")
    hold = np.asarray([archive.proxy(s, "right", "mug") for s in states])
    touch = np.asarray([any(row[2] > 0 and "object/mug" in row[:2] and fingers.intersection(row[:2])
                            for row in s["contacts"]) for s in states])
    rack = np.asarray([archive.touches(s, "object/mug", "object/rack") for s in states])
    table = np.asarray([any(archive.touches(s, "object/mug", name) for name in tables) for s in states])

    margin = np.column_stack((20 - np.abs(offset[:, 0]), 20 - np.abs(offset[:, 1]), z - 860))
    within = margin > 1000 * archive.EPS
    xy = within[:, :2].all(axis=1)
    high = within[:, 2]
    aligned = xy & high
    opened = right > .8 + archive.EPS
    first_hold = prior["first_right_grasp_proxy"]
    full_open = prior["first_reopen_after_proxy"]
    archive.check(first_hold is not None and full_open is not None, "Expected a held-to-open transition in the observed panel")
    begin_open = archive.first((times > first_hold) & (right > .2 + archive.EPS))
    left_hold = archive.first(archive.proxy(s, "left", "mug") for s in states)
    left_open = archive.first((times > left_hold) & (left > .8 + archive.EPS)) if left_hold is not None else None
    air = hold & ~table & (times < full_open)
    first_airborne = archive.first(np.r_[air[:-2] & air[1:-1] & air[2:], False, False])
    first_rack = archive.first(rack & (times >= first_airborne)) if first_airborne is not None else None
    first_table = archive.first(table & (times > first_airborne)) if first_airborne is not None else None
    first_table_after_right_hold = archive.first(table & (times > first_hold))
    loss3 = np.r_[~touch[:-2] & ~touch[1:-1] & ~touch[2:], False, False]
    touch_loss_reference = first_airborne if first_airborne is not None else first_hold
    first_touch_loss = archive.first(loss3 & (times > touch_loss_reference) & (times <= full_open - 3))
    before = (times >= first_hold) & (times < full_open)
    after = (times >= full_open) & opened
    geometric_before_open = times[before & aligned]
    first_captured_success = archive.first(aligned & opened)

    def snapshot(t):
        if t is None or not 0 <= t < len(states):
            return None
        return {
            "action": int(t), "mug_xy_offset_mm": [round_mm(v) for v in offset[t]], "mug_function_z_mm": round_mm(z[t]),
            "margins_x_y_z_mm": [round_mm(v) for v in margin[t]], "right_gripper_command": round_mm(right[t]),
            "failed_components": [key for key, valid in zip(("x", "y", "z", "right_open"), (*within[t], opened[t])) if not valid],
            "right_finger_touch": bool(touch[t]), "right_multifinger_hold": bool(hold[t]),
            "rack_touch": bool(rack[t]), "table_touch": bool(table[t]),
        }

    def best(mask):
        eligible = times[mask]
        return snapshot(int(eligible[np.argmax(margin[eligible].min(axis=1))])) if len(eligible) else None

    result = {
        "first_left_hold": left_hold, "first_left_open_after_hold": left_open, "first_right_hold": first_hold,
        "first_right_airborne_proxy": first_airborne, "first_rack_contact_after_airborne": first_rack,
        "first_table_contact_after_airborne": first_table, "first_table_contact_after_right_hold": first_table_after_right_hold,
        "phase_table_contact": first_table if first_airborne is not None else first_table_after_right_hold,
        "first_sustained_right_touch_loss_before_full_open": first_touch_loss,
        "right_opening_begins": begin_open, "first_right_full_open": full_open,
        "first_joint_official_condition_sample": first_captured_success, "pattern": prior["pattern"],
        "first_last_joint_geometry_before_full_open": ([int(geometric_before_open[0]), int(geometric_before_open[-1])]
                                                      if len(geometric_before_open) else None),
        "right_open_intervals_after_hold": int(np.sum(opened & ~np.r_[False, opened[:-1]] & (times > first_hold))),
        "right_held_before_q5": bool(hold[249]), "xy_inside_before_q6": bool(xy[299]),
        "joint_geometry_before_q6": bool(aligned[299]),
        "geometry_any_before_full_open": {"xy": bool((before & xy).any()), "z": bool((before & high).any()),
                                          "joint": bool((before & aligned).any())},
        "geometry_any_with_full_open": {"xy": bool((after & xy).any()), "z": bool((after & high).any()),
                                        "joint": bool((after & aligned).any())},
        "samples": {"right_airborne": snapshot(first_airborne), "rack_touch_after_airborne": snapshot(first_rack),
                    "table_touch_after_airborne": snapshot(first_table),
                    "table_touch_after_right_hold": snapshot(first_table_after_right_hold),
                    "before_q5": snapshot(249), "before_q6": snapshot(299),
                    "before_full_open": snapshot(full_open - 1), "first_full_open": snapshot(full_open),
                    "best_geometry_before_full_open": best(before), "best_geometry_with_full_open": best(after),
                    "terminal": snapshot(len(states) - 1)},
    }
    if seed in KEY_SEEDS:
        # Record the entire approach and release slice. Truncated successes end at their last real action.
        stop = min(len(states), full_open + 21 if seed == 3200007 else full_open + 6)
        result["measured_action_end_trace"] = [
            [t, *(round_mm(v) for v in offset[t]), round_mm(z[t]), round_mm(right[t]),
             bool(touch[t]), bool(hold[t]), bool(rack[t]), bool(table[t])]
            for t in range(249, stop)
        ]
    return result


def load_increment(path, spec, final, previous):
    archive.check(path.stat().st_size == spec["bytes"], f"Archive byte size differs: {path.name}")
    with path.open("rb") as stream:
        archive.check(hashlib.file_digest(stream, "sha256").hexdigest() == spec["sha256"], f"Archive SHA differs: {path.name}")
    payload, servers, run, packets = defaultdict(dict), {}, None, set()
    with tarfile.open(path, "r|gz") as bundle:
        head = bundle.next()
        archive.check(head.name == "snapshot_manifest.json", "Archive manifest missing")
        current = json.load(bundle.extractfile(head))
        slots = {slot: current["committed"][slot] for slot in current["includes"] if slot.startswith(TASK + "/")}
        archive.check(slots and all(final.get(slot) == row for slot, row in slots.items()) and not slots.keys() & previous,
                      "Increment differs from the final hanging_mug roster")
        targets = {PurePosixPath(row["path"]).parent: (slot, row) for slot, row in slots.items()}
        for member in bundle:
            if not member.isfile():
                continue
            name = PurePosixPath(member.name)
            if name.as_posix() == f"runs/{TASK}/run.json":
                run = json.load(bundle.extractfile(member))
                archive.check_protocol(run, TASK, True)
            elif name.as_posix() == f"runs/{TASK}/stages.jsonl":
                for row in map(json.loads, bundle.extractfile(member)):
                    if row["event"] == "policy_connected":
                        servers[row["attempt_id"]] = row["metadata"]
            elif name.parent in targets and name.name in FILES:
                archive.check(name.name not in payload[name.parent], f"Duplicate case artifact: {name.name}")
                payload[name.parent][name.name] = bundle.extractfile(member).read()
            elif name.parent.parent in targets and name.parent.name == "observations" and name.name.startswith("chunk_"):
                packets.add(name.parent.parent)
    archive.check(run and set(payload) == set(targets), f"Missing archived case or run record in {path.name}")
    rows = []
    for folder, (slot, canonical) in targets.items():
        raw = payload[folder]
        archive.check(set(raw) == FILES, f"Missing case artifacts: {slot}")
        hashes = {name: archive.sha(data) for name, data in raw.items()}
        episode = json.loads(raw["episode.json"])
        atlas = json.loads(raw["atlas.json"])
        server = servers[episode["attempt_id"]]
        archive.check(hashes["episode.json"] == canonical["sha256"] and episode["actual_seed"] == canonical["actual_seed"]
                      and episode["official_success"] is canonical["official_success"] and episode["task"] == TASK
                      and all(atlas[k] == episode[k] for k in archive.atlas.EPISODE_IDENTITY)
                      and server["variant"] == "original" and server["model_sha256"] == archive.atlas.CHECKPOINT_SHA,
                      f"Archived episode or original policy receipt differs: {slot}")
        events = [json.loads(line) for line in raw["trajectory.jsonl"].splitlines()]
        actions = [e for e in events if e["event"] == "executed_action"]
        archive.check([a["timestep"] for a in actions] == list(range(episode["timesteps"]))
                      and actions[-1]["official_eval_success"] is episode["official_success"], f"Original trajectory is incomplete: {slot}")
        selected = archive.analyze_physics(episode, atlas, raw["physics.jsonl.gz"],
                                           lambda initial, states: stages(initial, states, episode["actual_seed"]))
        archive.check(selected["pattern"] != "telemetry_incomplete", f"Incomplete physics at {slot}")
        queries = [{key: row[key] for key in ("chunk_index", "timestep", "noise", "input_sha256")}
                   for row in events if row["event"] == "paired_query" and row["chunk_index"] in (5, 6)]
        rows.append({"slot": slot, "seed": episode["actual_seed"], "official_success": episode["official_success"],
                     "executed_actions": episode["timesteps"], "scene_parameters": episode["scene_parameters"],
                     "archive": path.name, "episode_member": canonical["path"], "artifact_sha256": hashes,
                     "source_gpu": {key: server[key] for key in ("gpu_name", "gpu_uuid")},
                     "source_attempt_id": episode["attempt_id"], "query_5_6_receipts": queries,
                     "archived_observation_packet_present": folder in packets, **selected})
    return rows


def make_report(index, root):
    spec = {row["name"]: row for row in json.loads(index.read_bytes())["archive_order"]}
    last = list(spec.values())[-1]
    with tarfile.open(root / last["name"], "r|gz") as bundle:
        head = bundle.next()
        archive.check(head.name == "snapshot_manifest.json", "Final snapshot manifest missing")
        manifest = json.load(bundle.extractfile(head))
    final = {slot: receipt for slot, receipt in manifest["committed"].items() if slot.startswith(TASK + "/")}
    archive.check(digest_json(manifest) == ATLAS_HEAD and len(manifest["committed"]) == 1050 and len(final) == 24,
                  "Expected the fixed published 1050-episode Atlas and its 24 hanging_mug rows")
    seen = set()
    rows = []
    for name in INCREMENTS:
        part = load_increment(root / name, spec[name], final, seen)
        rows.extend(part)
        seen.update(row["slot"] for row in part)
    archive.check(seen == set(final), "Hanging mug archive coverage differs")
    rows.sort(key=lambda row: row["slot"])
    failures = [r for r in rows if not r["official_success"]]
    successes = [r for r in rows if r["official_success"]]
    archive.check(len(failures) == 15 and len(successes) == 9, "Public episode labels differ")
    strata = defaultdict(lambda: {"success": [], "failure": []})
    for row in rows:
        strata[row["scene_parameters"]["{A}"]]["success" if row["official_success"] else "failure"].append(row["seed"])
    summary = {
        "official_original_successes": len(successes), "official_original_failures": len(failures),
        "failure_components_at_first_full_open": Counter("+".join(r["samples"]["first_full_open"]["failed_components"]) for r in failures),
        "failures_with_same_asset_success": sum(len(r["failure"]) for r in strata.values() if r["success"]),
        "failures_touching_table_before_full_open": sum(r["phase_table_contact"] is not None
                                                       and r["phase_table_contact"] < r["first_right_full_open"] for r in failures),
        "failures_with_airborne_proxy_then_rack_then_table": sum(r["first_rack_contact_after_airborne"] is not None
                                                               and r["first_table_contact_after_airborne"] is not None
                                                               and r["first_rack_contact_after_airborne"] < r["first_table_contact_after_airborne"]
                                                               for r in failures),
        "failures_with_table_before_opening_begins": sum(r["phase_table_contact"] is not None
                                                         and r["right_opening_begins"] is not None
                                                         and r["phase_table_contact"] < r["right_opening_begins"]
                                                         for r in failures),
        "archived_observation_packets_present": sum(r["archived_observation_packet_present"] for r in rows),
    }
    return {"schema": "wsp-hanging-mug-observed-release-v1", "task": TASK, "source_index": index.name,
            "source_index_sha256": archive.sha(index.read_bytes()), "atlas_manifest_sha256": ATLAS_HEAD,
            "selected_archives": [{k: spec[name][k] for k in ("name", "bytes", "sha256")} for name in INCREMENTS],
            "task_source_sha256": archive.sha((archive.ACTOR_SOURCES / f"{TASK}.py").read_bytes()),
            "physics_reader_sha256": archive.sha(Path(archive.__file__).read_bytes()),
            "derivation_sha256": archive.sha(Path(__file__).read_bytes()),
            "thresholds": {"absolute_x_y_mm_each_strict_less_than": 20, "mug_function0_world_z_mm_strict_greater_than": 860,
                           "right_gripper_command_strict_greater_than": .8, "opening_begins_command_greater_than": .2,
                           "geometry_rounding_band_mm": 1000 * archive.EPS, "command_rounding_band": archive.EPS},
            "roles": {"pickup": "left", "hang": "right", "rack": "040_rack/base0"},
            "definitions": {"time": "Zero-based executed action ends; official success remains the recorded boolean.",
                            "hold": "Closed command and at least two driven right-finger contacts with the mug.",
                            "airborne_proxy": "Start of three consecutive hold samples without table contact.",
                            "phase_table_contact": "First table contact after the airborne proxy. For a case with no airborne proxy, first table contact after the confirmed right hold.",
                            "sustained_touch_loss": "Start of three consecutive samples without right-finger contact, after the airborne proxy (or the first right hold if unavailable) and before full opening.",
                            "geometry": "Mug functional point zero minus the midpoint of rack root and functional point zero in XY; Z is absolute world height.",
                            "sampling": "Action-end contact presence supports event order at this resolution. Official checks can occur at intermediate substeps. Rack-mug rows provide contact presence; contact point coordinates are saved for finger-to-actor rows.",
                            "selected_traces": "Public base7 pair 3200024/3200030 and delayed-height protection 3200007; each runs from t249 to its finite recorded endpoint or the stated post-open limit."},
            "trace_columns": TRACE_COLUMNS, "summary": summary, "same_asset_strata": strata, "episodes": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--archive-root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    archive.check(not args.output.exists(), "Choose a fresh output path")
    result = make_report(args.index, args.archive_root or args.index.parent)
    result["content_sha256"] = digest_json(result)
    serialized = json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(serialized + "\n")
    print(json.dumps({"path": str(args.output), "episodes": len(result["episodes"]), "sha256": archive.sha(args.output.read_bytes())}))


if __name__ == "__main__":
    main()
