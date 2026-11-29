"""Offline, scene-grouped analysis of the frozen original bottle Q2 vision probe."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np

from summarize import CHECKPOINT_SHA, LINGBOT_REVISION, is_sha256, read_object, require, write_report


TASKS = ("pick_dual_bottles", "pick_diverse_bottles")
VIEWS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
WRISTS = VIEWS[1:]
INPUT_KEYS = {"observation.state", *("observation.images." + camera for camera in VIEWS)}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rounded_command_matches(value, physical):
    return np.isfinite(value) and abs(value - physical) <= 0.0000501


def scene_id(key):
    return f"{key[0]}/{key[1]}"


def role(episode):
    left, right = (episode["arms"][s]["Q2_input_after_action99"] for s in ("left", "right"))
    if left is None or right is None:
        require(left is right is None, "Only one arm has a Q2 input")
        return "no_q2"
    require(left["action"] == right["action"] == 99, "Q2 must see the completed action 99")
    def bilateral(row):
        return len(set(row["driven_fingers_in_contact"])) >= 2
    right_held = bilateral(right) and right["left_or_right_functional0_z_mm"] > 890
    empty = (max(abs(v) for v in left["finger_joints_mm"]) <= 1 and left["applied_grip"] < .2
             and not left["driven_fingers_in_contact"] and left["bottle_on_table_contact"] and right_held)
    # The physical export rounds numeric samples. Its original screen is authoritative at a rounded boundary.
    original_empty = episode["exploratory_Q2_empty_left"]
    if empty != original_empty:
        near = (abs(max(abs(v) for v in left["finger_joints_mm"]) - 1) <= .0051
                or abs(left["applied_grip"] - .2) <= .000051
                or abs(right["left_or_right_functional0_z_mm"] - 890) <= .0051)
        require(near, "Physical empty-closure screen disagrees away from rounding boundaries")
    if original_empty:
        return "empty_failure" if not episode["official_success"] else "empty_success"
    hold = (left["applied_grip"] < .2 and bilateral(left) and not left["bottle_on_table_contact"]
            and left["left_or_right_functional0_z_mm"] > 890 and right_held and right["applied_grip"] < .2)
    return "successful_hold" if episode["official_success"] and hold else "other_observed"


def audit_queries(audit):
    require(audit["schema"] == "lingbot-randomized-capture-audit-v1"
            and audit["base_sha256"] == CHECKPOINT_SHA, "Wrong original capture audit")
    episodes, queries = {}, {}
    for row in audit["episodes"]:
        key = row["task"], row["actual_seed"]
        require(key not in episodes and row.get("episode_metadata_matched") is True,
                f"Unmatched or duplicated episode receipt {key}")
        episodes[key] = row
        for q in row["queries"]:
            triple = (*key, q["chunk_index"])
            require(triple not in queries and all(q.get(k) is True for k in
                    ("exact", "input_and_noise_matched", "executed_commands_matched"))
                    and q["executed_commands"] > 0, f"Unverified native query {triple}")
            queries[triple] = q
    require(0 < len(queries) == audit["saved_queries"] == audit["exact_queries"],
            "Incomplete native replay audit")
    return episodes, queries


def feature(path, row):
    require(is_sha256(row["sha256"]) and digest(path) == row["sha256"], f"Visual artifact hash mismatch: {path}")
    grid = np.asarray(row["grid"])
    require(tuple(row["view_order"]) == VIEWS and grid.shape == (3, 3) and grid.dtype.kind in "iu"
            and np.all(grid > 0) and np.all(grid.prod(axis=1) == 64 * 2**2),
            "Unexpected camera order or patch grid")
    with np.load(path, allow_pickle=False) as data:
        t = data["tokens"]
        p = data["mean_pooled"]
        require(tuple(data["view"].tolist()) == VIEWS and t.shape == (3, 64, 2048)
                and p.shape == (3, 2048) and t.dtype == p.dtype == np.float32
                and np.isfinite(t).all() and np.isfinite(p).all(),
                f"Invalid original visual tensors: {path}")
        canonical = t.mean(axis=1, dtype=np.float32)
        require(np.allclose(canonical, p, rtol=2e-6, atol=2e-6), f"Per-view mean mismatch: {path}")
        return p.astype(np.float64)


def check_snapshot(capture, key, q, row, original):
    task, seed = key
    paths = list((capture / task / task / "rollouts").glob(f"*_seed{seed}_*/observations/chunk_002.npz"))
    require(len(paths) == 1 and digest(paths[0]) == q["snapshot_sha256"], f"Wrong capture snapshot: {key}")
    with np.load(paths[0], allow_pickle=False) as raw:
        state = raw["state"]
        require(int(raw["actual_seed"]) == seed and int(raw["chunk_index"]) == 2
                and int(raw["noise_seed"]) == original["noise_seed"] and state.shape == (14,),
                f"Invalid original state or query: {key}")
        for cam in VIEWS:
            expected = q["input_sha256"]["observation.images." + cam]
            require(hashlib.sha256(raw[cam].tobytes()).hexdigest() == expected, f"Camera mismatch: {key}/{cam}")
        require(hashlib.sha256(state.tobytes()).hexdigest() == q["input_sha256"]["observation.state"]
                and float(state[6]) == row["left_gripper_in_state"]
                and float(state[13]) == row["right_gripper_in_state"], f"Gripper or original state mismatch: {key}")
        count = q["executed_commands"]
        commands = raw["action"]
        require(commands.shape == (50, 14) and 1 <= count <= len(commands) and np.isfinite(commands).all(),
                f"Invalid returned action block: {key}")
        issued = np.ascontiguousarray(commands[:count], dtype="<f4")
        action_hash = hashlib.sha256(issued.tobytes()).hexdigest()
        require(action_hash == original["observed_action_f32_sha256"],
                f"Executed action float32 bytes differ from original physics evidence: {key}")
        return {"instruction_sha256": hashlib.sha256(str(raw["task"].item()).encode("utf-8")).hexdigest(),
                "rechecked_executed_action_f32_sha256": action_hash, "rechecked_executed_commands": count}


def capture_provenance(capture, key, episode, queries):
    task, seed = key
    path, = (capture / task / task / "rollouts").glob(f"*_seed{seed}_*/episode.json")
    receipt = path.parent / "native_trace_receipt.json"
    if not receipt.is_file():
        return {"kind": "official_observed_scene_recapture", "capture_episode_sha256": digest(path)}
    proof = read_object(receipt)
    original_sha = episode["artifact_sha256"]["episode.json"]
    require(proof["schema"] == "wsp-observed-bottle-native-trace-diagnostic-v1"
            and proof["task"] == task and proof["original_seed"] == seed
            and proof["source_episode_sha256"] == digest(path) == original_sha
            and proof["new_official_scores"] == 0 and proof["original_expert_receipt_reused"] is True,
            f"Native reconstruction provenance differs for {key}")
    matched = {q: row for (t, s, q), row in queries.items() if (t, s) == key}
    require(sorted(matched) == sorted(q["query"] for q in proof["queries"]),
            f"Native reconstruction query roster differs for {key}")
    for row in proof["queries"]:
        q = row["query"]
        expected = matched[q]
        require(row["input_matches_original"] is True and row["executed_command_bytes_match"] is True
                and row["input_sha256"] == expected["input_sha256"]
                and row["noise_sha256"] == expected["noise_sha256"]
                and row["snapshot_sha256"] == expected["snapshot_sha256"]
                and digest(path.parent / "observations" / f"chunk_{q:03d}.npz") == expected["snapshot_sha256"],
                f"Native reconstruction packet differs for {key}/{q}")
    return {"kind": "native_packet_reconstruction", "source_episode_sha256": original_sha,
            "native_trace_receipt_sha256": digest(receipt), "original_expert_acceptance_reused": True,
            "new_official_scores": 0, "verified_queries": sorted(matched),
            "full_selected_prefix_replay_recorded": proof.get("verified_action_replay_complete")}


def read_inputs(physical_path, probe, capture):
    manifest_path, audit_path = probe / "visual_token_manifest.json", probe / "native_input_audit.json"
    phys, manifest, audit = (read_object(path) for path in (physical_path, manifest_path, audit_path))
    require(phys["schema"] == "lingbot-bottles-observational-screen-462-v1"
            and manifest["schema"] == "wsp-bottle-original-q2-vision-v1"
            and manifest["lingbot_revision"] == LINGBOT_REVISION, "Unexpected physical or visual protocol")
    episodes = {(p["task"], p["seed"]): p for p in phys["episodes"]}
    require(len(episodes) == len(phys["episodes"]) == phys["cohort"]["episodes"]
            and set(k[0] for k in episodes) == set(TASKS), "Invalid observed bottle cohort")
    audited, queries = audit_queries(audit)
    require(audited.keys() == episodes.keys(), "Capture and physical scene rosters differ")
    rows = {}
    for row in manifest["records"]:
        key = row["task"], row["seed"]
        require(row["query"] == 2 and key not in rows and key in episodes, f"Unexpected visual query {key}")
        rows[key] = row
    physical_q2 = {k for k, v in episodes.items() if any(q["query"] == 2 for q in v["queries"])}
    require(set(rows) == physical_q2 == {(t, s) for t, s, n in queries if n == 2}, "Q2 rosters differ")
    scenes, vectors = {}, {}
    for key, ep in sorted(episodes.items()):
        label = role(ep)
        require(audited[key]["official_success"] == ep["official_success"]
                and (label != "no_q2") == (key in rows)
                and all(ep["arms"][side]["Q2_issued"] == (key in rows) for side in ("left", "right")),
                f"Episode outcome or Q2 availability differs: {key}")
        scene = {"task": key[0], "seed": key[1], "role": label, "official_success": ep["official_success"],
                 "episode_steps": ep["steps"], "after_q2_observed_action_ends": max(0, ep["steps"] - 100),
                 "asset_pair": [ep["arms"][s]["asset"] for s in ("left", "right")],
                 "physical_artifact_sha256": ep["artifact_sha256"], "physical_archive": ep["archive"],
                 "original_episode_directory": ep["episode_directory"]}
        require(scene["asset_pair"] == [ep["scene_parameters"]["{A}"], ep["scene_parameters"]["{B}"]],
                f"Left/right assigned assets differ from official episode metadata: {key}")
        require(isinstance(ep["artifact_sha256"], dict) and all(is_sha256(v) for v in ep["artifact_sha256"].values())
                and {"episode.json", "trajectory.jsonl", "physics.jsonl.gz", "atlas.json"} <= ep["artifact_sha256"].keys(),
                f"Missing physical input hash: {key}")
        if capture is not None:
            scene["capture_provenance"] = capture_provenance(capture, key, ep, queries)
        scenes[key] = scene
        if key not in rows:
            continue
        row, q = rows[key], queries[(*key, 2)]
        original = [v for v in ep["queries"] if v["query"] == 2]
        require(len(original) == 1, f"Duplicate native Q2: {key}")
        orig = original[0]
        require(set(row["input_sha256"]) == INPUT_KEYS and all(is_sha256(v) for v in row["input_sha256"].values())
                and is_sha256(row["noise_sha256"]) and is_sha256(q["snapshot_sha256"])
                and row["input_sha256"] == q["input_sha256"] == orig["input_sha256"]
                and row["noise_sha256"] == q["noise_sha256"] == orig["noise_sha256"]
                and row["official_success"] == ep["official_success"] and q["timestep"] == orig["first_action"] == 100
                and q["executed_commands"] == orig["executed_tokens"]
                and is_sha256(orig["observed_action_f32_sha256"]), f"Original Q2 receipt mismatch: {key}")
        filename = row["path"]
        require(isinstance(filename, str) and Path(filename).name == filename, "Invalid visual artifact name")
        path = probe / filename
        vectors[key] = feature(path, row)
        input_record = {"images_and_state_sha256": row["input_sha256"], "noise_sha256": row["noise_sha256"],
                        "original_executed_action_f32_sha256": orig["observed_action_f32_sha256"],
                        "native_capture_sha256": q["snapshot_sha256"], "vision_artifact": filename,
                        "vision_sha256": row["sha256"], "vision_source_dtype": row["dtype"]}
        if capture is not None:
            input_record.update(check_snapshot(capture, key, q, row, orig))
        scene.update(receipt=input_record, executed_q2_commands=q["executed_commands"], arms={})
        for side in ("left", "right"):
            state = row[side + "_gripper_in_state"]
            a = ep["arms"][side]
            obs = a["Q2_input_after_action99"]
            require(rounded_command_matches(state, obs["applied_grip"]), f"Command disagrees with physics: {key}/{side}")
            scene["arms"][side] = {"model_state_command": state, "reported_applied_command": obs["applied_grip"],
                "finger_joints_mm": obs["finger_joints_mm"], "finger_contact_links": obs["driven_fingers_in_contact"],
                "object_on_table": obs["bottle_on_table_contact"], "functional_height_mm": obs["left_or_right_functional0_z_mm"],
                "tilt_deg": obs["bottle_long_axis_tilt_deg"], "wrist_in_bottle_mm": obs["wrist_in_bottle_frame_xyz_mm"],
                "wrist_in_bottle_R": obs["wrist_in_bottle_frame_R33"], "bottle_reset_mm": a["initial_root_xyz_mm"],
                "bottle_reset_quaternion_wxyz": a["initial_root_quaternion_wxyz"],
                "subsequent_bilateral_samples": a["after_Q2_observed_bilateral_contact_actions"]}
    sources = {"physical_evidence_sha256": digest(physical_path), "visual_manifest_sha256": digest(manifest_path),
               "native_audit_sha256": digest(audit_path), "source_checkpoint_sha256": CHECKPOINT_SHA,
               "lingbot_commit": LINGBOT_REVISION, "snapshot_bytes_rechecked_here": capture is not None}
    return scenes, vectors, sources


def rotation_gap(a, b):
    trace = np.sum(np.asarray(a) * np.asarray(b))
    return float(np.degrees(np.arccos(np.clip((trace-1)/2, -1, 1))))


def describe_pair(empty, hold, scenes, vectors):
    a, b = scenes[empty], scenes[hold]
    same_assets = a["asset_pair"] == b["asset_pair"]
    q_a, q_b = a["arms"]["left"]["model_state_command"], b["arms"]["left"]["model_state_command"]
    metric = {}
    for side in ("left", "right"):
        u, v = a["arms"][side], b["arms"][side]
        metric[side] = {"reset_xyz_distance_mm": float(np.linalg.norm(np.subtract(u["bottle_reset_mm"], v["bottle_reset_mm"]))),
                        "query_wrist_bottle_frame_distance_mm": float(np.linalg.norm(np.subtract(u["wrist_in_bottle_mm"], v["wrist_in_bottle_mm"]))),
                        "query_wrist_bottle_frame_angle_deg": rotation_gap(u["wrist_in_bottle_R"], v["wrist_in_bottle_R"]),
                        "query_tilt_difference_deg": u["tilt_deg"] - v["tilt_deg"],
                        "query_height_difference_mm": u["functional_height_mm"] - v["functional_height_mm"]}
    cost = float(np.hypot(metric["left"]["reset_xyz_distance_mm"], metric["right"]["reset_xyz_distance_mm"]))
    return {"id": scene_id(empty) + "__" + scene_id(hold), "empty": empty, "hold": hold,
            "stratum": "cross_scene_same_asset_pair" if same_assets else "cross_scene_different_assets",
            "same_left_asset": a["asset_pair"][0] == b["asset_pair"][0],
            "same_right_asset": a["asset_pair"][1] == b["asset_pair"][1],
            "left_commands": [q_a, q_b], "command_exact": q_a == q_b, "command_difference": q_a - q_b,
            "covariate_distance": metric, "reset_distance_cost_mm": cost,
            "input_receipts": [a["receipt"], b["receipt"]],
            "difference_norm": {view: float(np.linalg.norm(vectors[empty][i]-vectors[hold][i]))
                                for i, view in enumerate(VIEWS) if view in WRISTS}}


def select_disjoint(pairs):
    """Most distinct seed-family pairs, then least total reset-distance cost, then stable IDs."""
    by_anchor = defaultdict(list)
    for p in pairs:
        by_anchor[p["empty"]].append(p)
    anchors = sorted(by_anchor)
    seeds = sorted({key[1] for p in pairs for key in (p["empty"], p["hold"])})
    bit = {seed: 1 << i for i, seed in enumerate(seeds)}
    @lru_cache(maxsize=None)
    def solve(i, used):
        if i == len(anchors):
            return (0, 0., ())
        choices = [solve(i+1, used)]
        for p in by_anchor[anchors[i]]:
            mask = bit[p["empty"][1]] | bit[p["hold"][1]]
            if not used & mask:
                n, cost, ids = solve(i+1, used | mask)
                choices.append((n-1, cost+p["reset_distance_cost_mm"], tuple(sorted((*ids, p["id"])))))
        return min(choices)
    selected_ids = set(solve(0, 0)[2])
    return [p for p in pairs if p["id"] in selected_ids]


def alignment(held, candidates, vectors):
    excluded = {held["empty"][1], held["hold"][1]}
    pool = [p for p in candidates if not excluded.intersection((p["empty"][1], p["hold"][1]))]
    selected = select_disjoint(pool)
    result = {"excluded_seed_families_all_tasks": sorted(excluded), "eligible_remaining_pairs": len(pool),
              "disjoint_reference_pairs": [p["id"] for p in selected], "views": {}}
    if not selected:
        result["status"] = "insufficient_other_disjoint_scenes"
        return result
    for index, view in enumerate(VIEWS):
        if view not in WRISTS:
            continue
        delta = vectors[held["empty"]][index] - vectors[held["hold"]][index]
        sample = [vectors[p["empty"]][index] - vectors[p["hold"]][index] for p in selected]
        reference = np.mean(sample, axis=0)
        dot = float(np.sum(delta * reference, dtype=np.float64))
        scale = float(np.linalg.norm(delta)*np.linalg.norm(reference))
        result["views"][view] = {"dot": dot, "held_difference_norm": float(np.linalg.norm(delta)),
                                 "reference_mean_norm": float(np.linalg.norm(reference)),
                                 "cosine": float(np.clip(dot/scale, -1, 1)) if scale else None}
    left, right = (result["views"][v]["cosine"] for v in WRISTS)
    if left is None or right is None:
        result["status"] = "zero_difference_or_reference"
    else:
        result.update(status="measured", left_minus_right_cosine=left-right,
                      positive_left_exceeds_right=left > 0 and left > right)
    return result


def stratum_report(pairs, stratum, exact):
    subset = [p for p in pairs if p["stratum"] == stratum and p["command_exact"] == exact]
    def fold_counts(name):
        return dict(Counter(p[name]["status"] for p in subset if name in p))
    return {"stratum": stratum, "command_exact": exact, "candidate_pairs": len(subset),
            "unique_empty_scenes": len({p["empty"] for p in subset}),
            "unique_hold_scenes": len({p["hold"] for p in subset}),
            "maximum_disjoint_pairs": [p["id"] for p in select_disjoint(subset)],
            "within_stratum_fold_counts": fold_counts("within_stratum_leave_scenes_out"),
            "pooled_exploratory_fold_counts": fold_counts("exploratory_transfer_across_tasks_or_assets")}


def analyze(evidence, probe, capture=None):
    scenes, vectors, sources = read_inputs(evidence, probe, capture)
    empties = [k for k,v in scenes.items() if v["role"] == "empty_failure"]
    holds = [k for k,v in scenes.items() if v["role"] == "successful_hold"]
    pairs = [describe_pair(a,b,scenes,vectors) for a in empties for b in holds if a[0] == b[0] and a != b]
    for pair in pairs:
        # Keep exact command values apart, including 0 versus 0.00195. No nearest-command substitution.
        same = [p for p in pairs if p["stratum"] == pair["stratum"] and p["empty"][0] == pair["empty"][0]
                and p["left_commands"] == pair["left_commands"] and
                (p["stratum"] != "cross_scene_same_asset_pair" or
                 scenes[p["empty"]]["asset_pair"] == scenes[pair["empty"]]["asset_pair"])]
        pair["within_stratum_leave_scenes_out"] = alignment(pair, same, vectors)
        if pair["command_exact"]:
            pooled = [p for p in pairs if p["command_exact"] and p["left_commands"] == pair["left_commands"]]
            pair["exploratory_transfer_across_tasks_or_assets"] = alignment(pair, pooled, vectors)
    selected = select_disjoint(pairs)
    counts = [stratum_report(pairs, stratum, exact)
              for stratum in ("cross_scene_same_asset_pair", "cross_scene_different_assets")
              for exact in (True, False)]
    unmatched = [{"empty":scene_id(a),"same_task_successful_holds":sum(b[0]==a[0] for b in holds),
                  "same_task_same_asset_exact_command":sum(p["empty"]==a and p["command_exact"]
                      and p["stratum"]=="cross_scene_same_asset_pair" for p in pairs)} for a in empties]
    for pair in pairs:
        pair["empty"], pair["hold"] = scene_id(pair["empty"]), scene_id(pair["hold"])
    return {"schema":"wsp-bottle-q2-scene-grouped-visual-contrast-v1", "sources":sources,
            "definitions":{"features":"Each camera uses the same arithmetic mean of its 64 original vision tokens. Difference is empty minus successful hold; cosine compares with the mean difference of disjoint reference pairs.",
                "scene_unit":"One original Q2 per (task, actual seed). Exact replay is the same observation. Across tasks, equal numeric seeds are also excluded from a held fold.",
                "training_match":"Maximum count of disjoint seed-family pairs, then minimum sum of joint left/right reset-position distances; ID breaks ties. No visual feature chooses a match.",
                "physical_hold":"Successful official outcome, left closed bilateral contact off the table above 890 mm, right closed bilateral contact above 890 mm.",
                "command":"Exact equality uses the native model-state left gripper scalar. Different commands remain separate. Simulated contacts, finger coordinates and heights are offline labels only."},
            "roles":dict(Counter(s["role"] for s in scenes.values())),
            "same_scene_natural_pairs":0, "same_scene_status":"unavailable_one_original_Q2_per_scene",
            "counts_by_stratum":counts,
            "disjoint_pairs_across_catalog": [p["id"] for p in selected],
            "empty_scene_comparator_coverage":unmatched, "scenes":{scene_id(k):v for k,v in scenes.items()},
            "pairs":pairs, "decision":{"same_scene_replication":"insufficient_matched_natural_scenes",
                "actual_edit_ready":False, "candidate_weight_authorized":False}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, help="Frozen bottle phase physical evidence JSON")
    parser.add_argument("--probe", type=Path, help="Directory containing visual_token_manifest.json and native_input_audit.json")
    parser.add_argument("--capture", type=Path, help="Optional recapture root for independent snapshot, gripper and RGB byte checks")
    parser.add_argument("--output", type=Path, help="New JSON report path (stdout by default)")
    parser.add_argument("--self-test", action="store_true", help="Exercise pairing and leakage checks on synthetic differences only")
    args = parser.parse_args()
    if args.self_test:
        if any(v is not None for v in (args.evidence, args.probe, args.capture, args.output)):
            parser.error("--self-test is independent of all real inputs and outputs")
        self_test()
        return
    if args.evidence is None or args.probe is None:
        parser.error("Provide both --evidence and --probe")
    if args.output is not None and args.output.exists():
        parser.error("Choose a new report output path")
    write_report(analyze(args.evidence, args.probe, args.capture), args.output)


def self_test():
    tasks = TASKS
    keys = [(tasks[0], seed) for seed in (1,2,3,4,5,6)] + [(tasks[1],1),(tasks[1],7)]
    vec = {k:np.vstack((np.zeros(4),np.array([1.,0,0,0])*(i%2),np.array([0.,1,0,0])*(i%2)))
           for i,k in enumerate(keys)}
    def pair(i,j):
        return {"id":str(i)+"-"+str(j), "empty":keys[i], "hold":keys[j], "reset_distance_cost_mm":float(i+j)}
    test = pair(0,1)
    candidates = [test,pair(0,3),pair(2,1),pair(6,7),pair(2,3),pair(4,5),pair(2,5)]
    out = alignment(test,candidates,vec)
    require(out["status"]=="measured" and set(out["disjoint_reference_pairs"])=={"2-3","4-5"}
            and all(np.isclose(row["cosine"],1) for row in out["views"].values()), "Synthetic fold leakage")
    require(alignment(test,candidates[:4],vec)["status"]=="insufficient_other_disjoint_scenes",
            "Reused anchor/control or another task with the same seed entered an empty fold")
    require(alignment(test,[pair(2,3)],{k:np.zeros((3,4)) for k in keys})["status"]=="zero_difference_or_reference",
            "Zero-vector alignment must remain undefined")
    with tempfile.TemporaryDirectory(prefix="synthetic-bottle-vision-") as directory:
        path = Path(directory) / "test.npz"
        tokens = np.broadcast_to(np.arange(3, dtype=np.float32)[:,None,None], (3,64,2048)).copy()
        pooled = tokens.mean(axis=1, dtype=np.float32)
        np.savez_compressed(path, view=VIEWS, tokens=tokens, mean_pooled=pooled)
        row = {"sha256":digest(path), "view_order":VIEWS, "grid":[[1,16,16]]*3}
        require(np.array_equal(feature(path, row), pooled), "Synthetic camera pooling changed")
        np.savez_compressed(path, view=VIEWS, tokens=tokens, mean_pooled=pooled[::-1])
        row["sha256"] = digest(path)
        try:
            feature(path, row)
        except ValueError as error:
            require("mean mismatch" in str(error), "Synthetic wrong-pool test failed at the wrong check")
        else:
            raise AssertionError("An incorrect wrist-camera pool was admitted")
        # A numerical array-equality check would accept swapped IEEE signed zeros.
        task, seed = keys[0]
        snapshot = Path(directory) / task / task / "rollouts" / f"000_seed{seed}_test" / "observations" / "chunk_002.npz"
        snapshot.parent.mkdir(parents=True)
        cam = np.zeros((2, 2, 3), dtype=np.uint8)
        state = np.zeros(14, dtype=np.float32)
        commands = np.zeros((50, 14), dtype=np.float32)
        positive_hash = hashlib.sha256(commands[:3].tobytes()).hexdigest()
        commands[0,0] = -0.0
        expected_hash = hashlib.sha256(commands[:3].tobytes()).hexdigest()
        np.savez(snapshot, **{name:cam for name in VIEWS}, state=state, action=commands,
                 task="synthetic", actual_seed=seed, chunk_index=2, noise_seed=42)
        inputs = {"observation.images."+name: hashlib.sha256(cam.tobytes()).hexdigest() for name in VIEWS}
        inputs["observation.state"] = hashlib.sha256(state.tobytes()).hexdigest()
        receipt = {"snapshot_sha256":digest(snapshot), "executed_commands":3, "input_sha256":inputs}
        grips = {"left_gripper_in_state":0., "right_gripper_in_state":0.}
        original = {"noise_seed":42, "observed_action_f32_sha256":expected_hash}
        verified = check_snapshot(Path(directory), keys[0], receipt, grips, original)
        require(verified["rechecked_executed_action_f32_sha256"] == expected_hash, "Synthetic action hash mismatch")
        original["observed_action_f32_sha256"] = positive_hash
        try:
            check_snapshot(Path(directory), keys[0], receipt, grips, original)
        except ValueError as error:
            require("action float32 bytes differ" in str(error), "Synthetic signed-zero check failed elsewhere")
        else:
            raise AssertionError("An IEEE signed-zero action change was admitted")
    print(json.dumps({"status":"synthetic_pairing_pooling_and_byte_checks_passed","has_empirical_results":False}))


if __name__ == "__main__":
    main()
