#!/usr/bin/env python3
"""Verify released WSP files and recompute the public cohort totals."""
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys

sys.dont_write_bytecode = True
from bell.verify_report import audit as audit_bell

ROOT = Path(__file__).resolve().parent


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_json(relative):
    return json.loads((ROOT / relative).read_bytes())


def load_csv(relative):
    with (ROOT / relative).open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def sha256(relative):
    return hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()


def verify_files():
    checksums = {}
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        expected, relative = line.split("  ", 1)
        path = Path(relative)
        require(not path.is_absolute() and ".." not in path.parts and relative not in checksums,
                f"Invalid checksum path {relative}")
        require(sha256(relative) == expected, f"Checksum differs for {relative}")
        checksums[relative] = expected
    provenance = load_json("PROVENANCE.json")["files"]
    require(set(provenance) == checksums.keys() - {"PROVENANCE.json"}, "Provenance paths differ")
    for relative, entry in provenance.items():
        require(entry["sha256"] == checksums[relative] and entry["bytes"] == (ROOT / relative).stat().st_size,
                f"Provenance metadata differs for {relative}")
    return len(checksums)


def wilson(successes, count):
    z = 1.959963984540054
    rate = successes / count
    scale = 1 + z**2 / count
    centre = (rate + z**2 / (2 * count)) / scale
    spread = z * math.sqrt(rate * (1 - rate) / count + z**2 / (4 * count**2)) / scale
    return max(0, centre - spread), min(1, centre + spread)


def verify_atlas():
    atlas = load_csv("atlas/trials.csv")
    tasks = load_csv("atlas/task_summary.csv")
    archives = load_json("atlas/source_archives.json")["archives"]
    archive_names = {row["name"] for row in archives}
    require(len(atlas) == 1050 and len(archive_names) == len(archives) == 39, "Atlas study coverage differs")
    require(len({r["trial_id"] for r in atlas}) == len({(r["task"], r["actual_scene_seed"]) for r in atlas}) == 1050,
            "Duplicate Atlas case")
    require(all(r["setting"] == "demo_randomized" and r["instruction_type"] == "unseen"
                and r["official_success"] in {"0", "1"} and r["source_archive"] in archive_names for r in atlas),
            "Incompatible Atlas trial condition")
    runs = {row["trial_id"]: row for row in atlas}
    counts = Counter((r["task"], r["official_success"]) for r in atlas)
    require(len({r["task"] for r in atlas}) == len(tasks) == 50, "Atlas task coverage differs")
    require(sum(int(r["official_success"]) for r in atlas) == 893, "Atlas success count differs")
    for task in tasks:
        successes, failures = counts[task["task"], "1"], counts[task["task"], "0"]
        total = successes + failures
        require((successes, failures, total) == tuple(int(task[k]) for k in ("successes", "failures", "episodes")),
                f"Recorded task totals differ for {task['task']}")
        lower, upper = wilson(successes, total)
        require(math.isclose(lower, float(task["wilson95_lower"]), abs_tol=1e-9)
                and math.isclose(upper, float(task["wilson95_upper"]), abs_tol=1e-9),
                f"Wilson interval differs for {task['task']}")
    failures = load_json("atlas/diagnostics/failure_cases.json")["failure_cases"]
    require({r["trial_id"] for r in failures} == {r["trial_id"] for r in atlas if r["official_success"] == "0"}
            and len(failures) == 157, "Atlas failure-case roster differs")
    for row in failures:
        trial = runs[row["trial_id"]]
        require(row["official_episode_sha256"] == trial["episode_sha256"]
                and row["archived_atlas_sha256"] == trial["archived_atlas_sha256"]
                and row["pattern"] == trial["observed_failure_pattern"], f"Failure linkage differs for {row['trial_id']}")
    query_ids = defaultdict(set)
    with gzip.open(ROOT / "atlas/query_fingerprints.jsonl.gz", "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            case = runs[row["trial_id"]]
            query = row["query_index"]
            require(query not in query_ids[row["trial_id"]], "Repeated Atlas query index")
            query_ids[row["trial_id"]].add(query)
            if query == 0:
                require(row["input_sha256"] == json.loads(case["first_policy_input_fingerprints_json"])
                        and row["bf16_noise_sha256"] == case["first_policy_bf16_noise_sha256"],
                        f"First-query noise or input differs for {row['trial_id']}")
    for case in atlas:
        require(query_ids[case["trial_id"]] == set(range(int(case["policy_queries"]))),
                f"Query witness count differs for {case['trial_id']}")
    return {"tasks": len(tasks), "successes": 893, "failures": 157,
            "policy_queries": sum(len(indices) for indices in query_ids.values())}


def verify_bell():
    aggregate = load_json("bell/independent_aggregate.json")
    contact = load_json("bell/mechanism/formal_contact_progression.json")
    independent = load_json("bell/independent_verification.json")
    report = audit_bell(aggregate, contact)
    require({**report, "release_bytes_sha256": sha256("bell/independent_aggregate.json")} == independent,
            "Native Bell result differs from the independent paired aggregate audit")
    counts = load_json("bell/results.json")
    require(counts["primary"] == report["primary"] and counts["shared_subset"] == report["controls"],
            "Bell plotting data differs from the audit")
    pairing = load_json("bell/pairing_audit.json")
    require(pairing["completed_rollouts"] == sum(pairing["completed_by_arm"].values()) == 540
            and pairing["completed_by_arm"] == aggregate["assigned_rollouts"]
            and pairing["native_aggregate_sha256"] == aggregate["native_aggregate_sha256"], "Bell pairing receipt differs")
    public = load_csv("bell/mechanism/public48_trials.csv")
    require(len({row["pair_id"] for row in public}) == len(public) == 48, "Public Bell validation count differs")
    public_results = load_json("bell/mechanism/public48_validation_results.json")["groups"]
    conditions = {"first24": "public_validation_first24", "additional24": "public_validation_additional24"}
    for contrast in ("first24", "additional24", "all48"):
        rows = [r for r in public if contrast == "all48" or r["cohort"] == conditions[contrast]]
        cells = Counter((r["original_official_success"], r["proposed_official_success"]) for r in rows)
        observed = (len(rows), cells["1", "0"] + cells["1", "1"], cells["0", "1"] + cells["1", "1"],
                    cells["0", "1"], cells["1", "0"])
        expected = tuple(public_results[contrast]["all"][k] for k in ("n", "original_success", "edited_success", "repair", "regress"))
        require(observed == expected, f"Public Bell validation totals differ for {contrast}")
    return {"official_rollouts": pairing["completed_rollouts"], "primary": report["primary"],
            "earlier_public_validation_pairs": len(public)}


def verify_clean():
    cases = load_csv("development/clean50/trials.csv")
    report = load_json("development/clean50/results.json")["arm_counts"]
    require(len({row["task"] for row in cases}) == len(cases) == 50, "Clean development task roster differs")
    counts = {arm: sum(int(row[f"{arm}_success"]) for row in cases) for arm in report}
    require(all(n == report[arm]["successes"] for arm, n in counts.items()), "Clean development totals differ")
    return counts


def main():
    print(json.dumps({"files_verified": verify_files(), "atlas": verify_atlas(), "bell": verify_bell(),
                      "clean_screen": verify_clean()}, indent=2))


if __name__ == "__main__":
    main()
