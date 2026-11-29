#!/usr/bin/env python3
"""Compare commanded joints on identical public validation inputs before state diverges."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from statistics import median
import tarfile


def read_trials(paths):
    trials, summaries = {}, []
    for path in paths:
        parts = defaultdict(dict)
        with tarfile.open(path, "r:gz") as archive:
            for item in archive:
                if not item.isfile():
                    continue
                name = item.name.lstrip("./")
                if name == "candidate/paired/quick_pair_summary.json":
                    summaries.append(json.load(archive.extractfile(item)))
                if "/rollouts/" not in name:
                    continue
                parent, _, leaf = name.rpartition("/")
                if leaf in {"episode.json", "trajectory.jsonl"}:
                    parts[parent][leaf] = archive.extractfile(item).read()
        for parent, files in parts.items():
            if not parent.startswith(("original/", "candidate/paired/")):
                raise ValueError("Unrecognized public rollout path")
            raw = files["episode.json"]
            episode = json.loads(raw)
            kind = "original" if parent.startswith("original/") else "candidate"
            key = kind, episode["actual_seed"]
            if key in trials or episode["task"] != "click_bell":
                raise ValueError("Duplicate or unrelated rollout")
            actions, queries = {}, {}
            for line in files["trajectory.jsonl"].splitlines():
                row = json.loads(line)
                if row["event"] == "paired_query":
                    query = row["chunk_index"]
                    if query in queries:
                        raise ValueError("Repeated query index")
                    queries[query] = row
                elif row["event"] == "executed_action":
                    step = row["timestep"]
                    if step in actions or len(row["action"]) != 14:
                        raise ValueError("Invalid commanded action")
                    actions[step] = row
            if sorted(actions) != list(range(episode["timesteps"])) or sorted(queries) != list(range(episode["policy_queries"])):
                raise ValueError("Incomplete public trajectory")
            trials[key] = (episode, hashlib.sha256(raw).hexdigest(), actions, queries)
    summary = next(s for s in summaries if s["stage"] == "expanded")
    first = next(s for s in summaries if s["stage"] == "first")
    if (not summary["complete"] or summary["split_role"] != "validation" or len(summary["scenes"]) != 48
            or summary["scenes"][:24] != first["scenes"] or summary["candidate_sha256"] != first["candidate_sha256"]
            or len(trials) != 96):
        raise ValueError("Expected the complete public 24+24 study")
    return summary, trials


def compare(row, trials):
    seed, arm = row["seed"], row["arm"]
    a, ad, aa, aq = trials["original", seed]
    b, bd, ba, bq = trials["candidate", seed]
    if (ad != row["source_episode_sha256"] or bd != row["candidate_episode_sha256"]
            or a["official_success"] != row["original_success"] or b["official_success"] != row["candidate_success"]):
        raise ValueError("Pair does not match its committed evidence")
    common = sorted(aq.keys() & bq.keys())
    if not all(aq[q]["noise"] == bq[q]["noise"] for q in common):
        raise ValueError("Different BF16 noise within a pair")
    same = [q for q in common if aq[q]["input_sha256"] == bq[q]["input_sha256"]]
    if same != row["identical_input_query_indices"] or len(common) != row["matched_common_noise_queries"]:
        raise ValueError("Input equality differs from the registered score")
    left, right = range(6), range(7, 13)
    active, inactive = (right, left) if arm == "right" else (left, right)
    result = {"seed": seed, "arm": arm, "original_success": a["official_success"],
              "candidate_success": b["official_success"],
              "candidate_first_contact": row["candidate_first_fingertip_contact_action"],
              "identical_input_query_indices": same, "identical_input_chunks": []}
    shared_actions = aa.keys() & ba.keys()
    for query in same:
        steps = sorted(t for t in shared_actions if aa[t]["chunk_index"] == ba[t]["chunk_index"] == query)
        def difference(joints):
            return [(t, max(abs(aa[t]["action"][j] - ba[t]["action"][j]) for j in joints)) for t in steps]
        left_values, right_values = difference(active), difference(inactive)
        first = next((t for t, delta in left_values if delta > 1e-6), None)
        result["identical_input_chunks"].append({
            "query": query, "compared_actions": len(steps), "first_active_shift_step": first,
            "max_active_shift_rad": max((x for _, x in left_values), default=0.),
            "max_inactive_shift_rad": max((x for _, x in right_values), default=0.),
        })
    for t in (99, 110):
        # Fixed physical timing evidence for pairs still pre-contact in both branches.
        contact = (row["original_first_fingertip_contact_action"], row["candidate_first_fingertip_contact_action"])
        if t in shared_actions and all(c is None or c > t for c in contact):
            positions = [[1000 * value for value in x[t]["bell_geometry"]["tcp_minus_bell_top_m"]] for x in (aa, ba)]
            result[f"precontact_wrist_relative_xyz_at_{t}_mm"] = positions
    return result


def describe(rows):
    q0 = [c for r in rows for c in r["identical_input_chunks"] if c["query"] == 0]
    before_touch = Counter()
    for row in rows:
        hit = row["candidate_first_contact"]
        if hit is None:
            continue
        for chunk in row["identical_input_chunks"]:
            step = chunk["first_active_shift_step"]
            if step is not None and step < hit:
                before_touch[chunk["query"]] += 1
                break
    xyz = [r["precontact_wrist_relative_xyz_at_110_mm"] for r in rows
           if "precontact_wrist_relative_xyz_at_110_mm" in r]
    values = [pair[1][2] - pair[0][2] for pair in xyz]
    return {"pairs": len(rows), "identical_q0": len(q0),
            "q0_pairs_with_active_joint_shift": sum(x["max_active_shift_rad"] > 1e-6 for x in q0),
            "median_max_q0_active_joint_shift_rad": median([x["max_active_shift_rad"] for x in q0]) if q0 else None,
            "median_max_q0_inactive_joint_shift_rad": median([x["max_inactive_shift_rad"] for x in q0]) if q0 else None,
            "first_contact_preceded_by_shift_on_identical_input": sum(before_touch.values()),
            "first_identical_input_shift_query_before_contact": dict(sorted(before_touch.items())),
            "precontact_pairs_at_step_110": len(values),
            "median_measured_z_shift_at_step_110_mm": median(values) if values else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary, trials = read_trials(args.archives)
    rows = [compare(r, trials) for r in summary["scenes"]]
    groups = defaultdict(list)
    for row in rows:
        transition = ("preserved" if row["candidate_success"] else "regressed") if row["original_success"] else (
            "repaired" if row["candidate_success"] else "still_failed")
        groups[row["arm"] + "_" + transition].append(row)
    report = {"scope": "public Bell validation, exact common query inputs and BF16 draws",
              "candidate_sha256": summary["candidate_sha256"], "original_panel_sha256": summary["original_panel_sha256"],
              "groups": {key: describe(value) for key, value in sorted(groups.items())}, "pairs": rows}
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
    print(json.dumps(report["groups"], sort_keys=True))


if __name__ == "__main__":
    main()
