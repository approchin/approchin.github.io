#!/usr/bin/env python3
"""Archive paired RoboTwin shards and aggregate one complete, disjoint 50-task experiment."""

import argparse
from collections import Counter
from contextlib import redirect_stdout
import errno
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase2"))
import paired_eval as paired


PACK_SCHEMA = "wsp-paired-task-shard-v1"
AGG_SCHEMA = "wsp-official-50-shard-aggregate-v1"
ROBOTWIN_REV = "13c3c47ff4312dd62484bcd51be034af55c062d1"
LINGBOT_REV = "fbf10a91df806cb8a5807f8fe1052dc7c6d1d3ef"
BASE_REV = "3e0c7c476bde3daaac00f79f3741a292a299f60a"
PHASE1_SHA = "1a487e057e240a9c3a165e0e5014a75e0fa834cd8db5f36fa874cf26719633f5"
COMPARATOR_SHA = "28d9218ebe43b8196dedcf9c652c8bc80ee1cb8eb44e1176c9d1b85673e344cd"
LINGBOT_DEPLOYMENT_DIGEST = "f5d3fb918db21e085071f37e3077f627e89069d8bb6b5bb6bec7682098788383"
DEFAULT_PLAN = Path(__file__).with_name("official_shards.json")


def unique_fields(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"Duplicate JSON field {key}")
        result[key] = value
    return result


def read(path):
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_fields)


def content_hash(data):
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def require(test, message):
    if not test:
        raise ValueError(message)


def is_sha(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def check_fields(data, expected, label):
    for key, value in expected.items():
        actual = data.get(key)
        if type(value) is float:
            same = type(actual) in (float, int) and math.isclose(actual, value, rel_tol=1e-10, abs_tol=1e-9)
        elif isinstance(value, dict):
            require(isinstance(actual, dict) and set(actual) == set(value), f"{label}.{key} field set differs")
            check_fields(actual, value, f"{label}.{key}")
            continue
        else:
            same = type(actual) is type(value) and actual == value
        require(key in data and same, f"{label}.{key} differs from the verified value")


def catalog(plan_path):
    plan = read(plan_path)
    check_fields(plan, {"robotwin_revision": ROBOTWIN_REV, "catalog_sha256": paired.CATALOG_SHA, "tasks": 50}, "plan")
    tasks = [t for shard in plan["shards"] for t in shard["tasks"]]
    require(len(tasks) == len(set(tasks)) == 50 and paired.all_official(tasks), "Plan does not name the pinned 50 tasks exactly once")
    return set(tasks)


def common_protocol(proto, task_set, original):
    arm = proto["arm"]
    tasks = proto["tasks"]
    require(len(tasks) == len(task_set) and set(tasks) == task_set, "Run protocol and reported task sets differ")
    n, run_seed, split = proto["episodes_per_task"], proto["run_seed"], proto["split"]
    require(type(n) is int and 1 <= n <= 100 and type(run_seed) is int and 0 <= run_seed <= 42948, "Invalid episode quota or run seed")
    require(split in ("dev", "holdout") and (run_seed < 2) == (split == "dev"), "Split and seed range disagree")
    sha = arm["model_sha256"]
    require(is_sha(sha) and (sha == paired.SOURCE_SHA) == original and (arm["variant"] == "original") == original,
            "Incorrect original/edited model identity")
    check_fields(proto, {"initial_candidate_seed": 100000 * (1 + run_seed), "lingbot_git": LINGBOT_REV,
                        "robotwin_git": ROBOTWIN_REV, "base_revision": BASE_REV, "base_sha256": paired.SOURCE_SHA,
                        "official_instruction_pool_size": 100, "policy_action_chunk_size": 50, "runner_sha256": PHASE1_SHA,
                        "checkpoint_revision_expected_on_server": BASE_REV if original else "sha256:" + sha}, "run")
    check_fields(arm, {"pair_protocol": paired.PAIR_PROTOCOL, "config_sha256": paired.CONFIG_HASHES}, "policy")
    require(is_sha(arm["paired_runner_sha256"]) and paired.replay_core(arm) == paired.OLD_REPLAY_SHA, "Unrecognized paired replay core")
    source_hashes = dict(proto["robotwin_file_sha256"])
    for task in tasks:
        for filename in (f"envs/{task}.py", f"description/task_instruction/{task}.json"):
            require(is_sha(source_hashes.pop(filename, None)), f"Missing source hash for {filename}")
    shared_files = {"script/eval_policy.py", "envs/_base_task.py", "envs/robot/robot.py",
                    "description/utils/generate_episode_instructions.py", f"task_config/{proto['task_setting']}.yml",
                    paired.CATALOG_PATH, "task_config/_embodiment_config.yml", "task_config/_camera_config.yml"}
    require(set(source_hashes) == shared_files and source_hashes[paired.CATALOG_PATH] == paired.CATALOG_SHA
            and all(is_sha(x) for x in source_hashes.values()), "Common RoboTwin source hashes are incomplete")
    require(content_hash(proto["lingbot_file_sha256"]) == LINGBOT_DEPLOYMENT_DIGEST, "LingBot deployment file hashes differ")
    purpose = proto["evaluation_purpose"]
    require(purpose in ("screening", "pilot", "validation") and (n > 2 or purpose == "screening"), "Invalid screening/validation label")
    return {
        "split": split, "run_seed": run_seed, "initial_candidate_seed": proto["initial_candidate_seed"],
        "episodes_per_task": n, "task_setting": proto["task_setting"], "instruction_type": proto["instruction_type"],
        "evaluation_purpose": purpose, "robotwin_revision": ROBOTWIN_REV, "lingbot_revision": LINGBOT_REV,
        "base_revision": BASE_REV, "runner_sha256": PHASE1_SHA, "replay_core_sha256": paired.replay_core(arm),
        "pair_protocol": paired.PAIR_PROTOCOL, "config_sha256": arm["config_sha256"], "catalog_sha256": paired.CATALOG_SHA,
        "lingbot_sources_sha256": content_hash(proto["lingbot_file_sha256"]),
        "robotwin_common_sources_sha256": content_hash(source_hashes),
    }


def count_pair_counts(rows):
    counts = Counter(paired.OUTCOMES[r["original"], r["edited"]] for r in rows)
    return {k: counts[k] for k in paired.OUTCOMES.values()}


def validate(body, allowed):
    report = body["comparison"]
    orig = body["original_run"]["protocol"]
    edit = body["edited_run"]["protocol"]
    tasks = set(report["per_task"])
    require(tasks and tasks <= allowed, "Empty or unofficial task set")
    cfg = common_protocol(orig, tasks, True)
    require(cfg == common_protocol(edit, tasks, False), "Original and edited run protocols differ")
    require(orig["robotwin_file_sha256"] == edit["robotwin_file_sha256"], "Per-task simulator or prompt sources differ")
    n, k = cfg["episodes_per_task"], len(tasks)
    seed_start = cfg["initial_candidate_seed"]
    check_fields(report, {"matched_exactly": True, "mismatches": [], "original_sha256": paired.SOURCE_SHA,
                          "edited_sha256": edit["arm"]["model_sha256"], "split": cfg["split"],
                          "episodes_per_task": n, "evaluation_purpose": cfg["evaluation_purpose"],
                          "runner_files_identical": orig["arm"]["paired_runner_sha256"] == edit["arm"]["paired_runner_sha256"]},
                 "comparison")
    check_fields(report["coverage"], {"official_task_count": 50, "original_planned_tasks": k, "edited_planned_tasks": k,
                                      "completely_paired_tasks": k, "official_50_complete_and_paired": k == 50}, "coverage")
    require(type(report["pairs_on_different_physical_gpu"]) is int and 0 <= report["pairs_on_different_physical_gpu"] <= n*k,
            "Invalid physical-GPU pairing count")
    grouped = {task: {} for task in tasks}
    for row in report["scenes"]:
        task, seed = row["task"], row["seed"]
        require(task in tasks and type(seed) is int and seed not in grouped[task], f"Unexpected or duplicate scene {task}/{seed}")
        require(type(row["original"]) is bool and type(row["edited"]) is bool, f"Invalid outcome in {task}/{seed}")
        check_fields(row, {"paired_outcome": paired.OUTCOMES[row["original"], row["edited"]]}, f"{task}/{seed}")
        require(all(type(row.get(x)) is int and row[x] > 0 for x in ("original_steps", "edited_steps")), "Invalid step counts")
        grouped[task][seed] = row
    for task, by_seed in grouped.items():
        require(len(by_seed) == n, f"{task} has {len(by_seed)} paired scenes, expected {n}")
        next_seed = seed_start
        for seed in sorted(by_seed):
            require(next_seed <= seed < next_seed + 200, f"{task}/{seed} outside official candidate window")
            next_seed = seed + 1
        rows = list(by_seed.values())
        a, b = sum(r["original"] for r in rows), sum(r["edited"] for r in rows)
        counts = count_pair_counts(rows)
        expected = {"target_per_arm": n, "paired_scene_count": n, "complete_and_matched": True, "mismatches": [],
                    "original_total": n, "edited_total": n, "original_only_seeds": [], "edited_only_seeds": [],
                    "original_successes": a, "edited_successes": b, "original_success_rate": a/n,
                    "edited_success_rate": b/n, "delta_successes": b-a, "delta_percentage_points": 100*(b-a)/n,
                    "paired_counts": counts, "exact_two_sided_mcnemar_p": float(paired.exact_mcnemar(counts))}
        check_fields(report["per_task"][task], expected, task)
    rows = report["scenes"]
    a, b = sum(r["original"] for r in rows), sum(r["edited"] for r in rows)
    micro = {"original_rate": a/(n*k), "edited_rate": b/(n*k), "delta_percentage_points": 100*(b-a)/(n*k)}
    expected = {"paired_scene_count": n*k, "original_total": n*k, "edited_total": n*k, "original_successes": a,
                "edited_successes": b, "delta_successes": b-a, "paired_counts": count_pair_counts(rows),
                "micro": micro, "macro": micro,
                "exact_two_sided_mcnemar_p": float(paired.exact_mcnemar(count_pair_counts(rows))) if k == 1 else None}
    check_fields(report, expected, "comparison")
    return cfg


def locate(report_path, report, explicit, sha):
    if explicit:
        path = explicit / "run.json" if explicit.is_dir() else explicit
        require(path.is_file(), f"Missing run receipt: {path}")
        return path
    paths = sorted((report_path.parent / report["split"]).glob("*/run.json"))
    matches = [p for p in paths if read(p)["protocol"]["arm"]["model_sha256"] == sha]
    require(len(matches) == 1, f"Expected one run.json for {sha} next to {report_path}. Use explicit arm paths with pack.")
    return matches[0]


def archive(report_path, original_path, edited_path, saved_only, allowed):
    report = read(report_path)
    a = locate(report_path, report, original_path, report["original_sha256"])
    b = locate(report_path, report, edited_path, report["edited_sha256"])
    body = {"comparison": report, "original_run": read(a), "edited_run": read(b),
            "input_files_sha256": {name: paired.hash_file(path) for name, path in (
                ("comparison", report_path), ("original_run", a), ("edited_run", b))},
            "pairing_evidence": "saved_comparator_and_run_receipts" if saved_only else "recomputed_from_episode_trajectories",
            "raw_recheck_comparator_sha256": None if saved_only else paired.hash_file(Path(paired.__file__))}
    first_runtime = {}
    for role, run_path in (("original", a), ("edited", b)):
        receipt_path = run_path.parent / "server-source.json"
        if receipt_path.is_file():
            server = read(receipt_path)
            require(server["model_sha256"] == body[role + "_run"]["protocol"]["arm"]["model_sha256"],
                    f"{role} server receipt disagrees with run.json")
            first_runtime[role] = {k: server.get(k) for k in ("gpu_name", "gpu_uuid", "torch", "cuda", "policy_precision")}
    body["first_server_receipts"] = first_runtime
    validate(body, allowed)
    if not saved_only:
        require(body["raw_recheck_comparator_sha256"] == COMPARATOR_SHA, "Raw recheck needs the pinned multi-task comparator")
        captured = io.StringIO()
        with redirect_stdout(captured):
            code = paired.compare(argparse.Namespace(original=a.parent, edited=b.parent, require_all=False))
        require(code == 0 and json.loads(captured.getvalue()) == report,
                "Saved paired comparison differs from a fresh verification of both episode journals")
    return {"schema": PACK_SCHEMA, "content_sha256": content_hash(body), "data": body}


def unpack(path, saved_only, allowed):
    data = read(path)
    if data.get("schema") != PACK_SCHEMA:
        data = archive(path, None, None, saved_only, allowed)
    body = data["data"]
    require(data["content_sha256"] == content_hash(body), "Packed shard content digest mismatch")
    require((body["pairing_evidence"], body["raw_recheck_comparator_sha256"]) in (
                ("recomputed_from_episode_trajectories", COMPARATOR_SHA), ("saved_comparator_and_run_receipts", None))
            and set(body["input_files_sha256"]) == {"comparison", "original_run", "edited_run"}
            and all(is_sha(v) for v in body["input_files_sha256"].values()), "Malformed source receipts")
    return body, validate(body, allowed), data["content_sha256"]


def aggregate(args, allowed):
    expected = {"split": args.split, "run_seed": args.run_seed, "episodes_per_task": args.episodes_per_task,
                "evaluation_purpose": paired.purpose(args.purpose, args.episodes_per_task),
                "task_setting": args.setting, "instruction_type": args.instruction_type}
    cohort = None
    claims, summaries, sources, errors = {}, {}, [], []
    for path in args.inputs:
        try:
            body, cfg, sha = unpack(path, args.saved_comparisons, allowed)
            report = body["comparison"]
            check_fields(cfg, expected, "intended_protocol")
            require(report["edited_sha256"] == args.edited_sha, "Unexpected edited checkpoint SHA-256")
            if cohort is None:
                cohort = cfg
            require(cfg == cohort, "Source, flow sampling or evaluation protocol differs across shards")
            for task, row in report["per_task"].items():
                claims.setdefault(task, []).append(str(path))
                summaries[task] = row
            sources.append({"path": str(path), "content_sha256": sha, "pairing_evidence": body["pairing_evidence"],
                            "tasks": sorted(report["per_task"]), "first_server_receipts": body.get("first_server_receipts", {}),
                            "physical_gpu_differences": report["pairs_on_different_physical_gpu"]})
        except (OSError, KeyError, TypeError, AttributeError, ValueError) as exc:
            errors.append({"path": str(path), "error": str(exc)})
    duplicates = {task: files for task, files in claims.items() if len(files) != 1}
    verified = sorted(set(claims) - set(duplicates))
    missing = sorted(allowed - set(claims))
    complete = not (errors or duplicates or missing) and len(verified) == 50
    headline = None
    if complete:
        n, counts = args.episodes_per_task, Counter()
        for row in summaries.values():
            counts.update(row["paired_counts"])
        a = counts["both_succeed"] + counts["regressed"]
        b = counts["both_succeed"] + counts["repaired"]
        old_macro = sum(summaries[t]["original_success_rate"] for t in verified)/50
        new_macro = sum(summaries[t]["edited_success_rate"] for t in verified)/50
        headline = {"official_tasks": 50, "paired_scenes": 50*n, "original_successes": a, "edited_successes": b,
                    "delta_successes": b-a, "paired_counts": dict(counts),
                    "micro": {"original_rate": a/(50*n), "edited_rate": b/(50*n), "delta_percentage_points": 100*(b-a)/(50*n)},
                    "macro": {"original_rate": old_macro, "edited_rate": new_macro,
                              "delta_percentage_points": 100*(new_macro-old_macro)}}
    status = "invalid" if errors or duplicates else ("complete" if complete else "partial")
    result = {"schema": AGG_SCHEMA, "status": status, "original_sha256": paired.SOURCE_SHA, "edited_sha256": args.edited_sha,
              "intended_protocol": expected, "verified_protocol": cohort, "catalog_sha256": paired.CATALOG_SHA,
              "verified_task_count": len(verified), "official_task_count": 50, "verified_tasks": verified, "missing_tasks": missing,
              "duplicate_tasks": duplicates, "errors": errors, "sources": sources, "headline": headline,
              "per_task": {t: summaries[t] for t in verified}}
    return result, 0 if complete or (args.progress and status == "partial") else 1


def write_result(path, value, immutable):
    encoded = json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    if path is None:
        print(encoded, end="")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".wsp-shards-", dir=path.parent) as directory:
        staged = Path(directory) / "result.json"
        staged.write_text(encoded, encoding="utf-8")
        if immutable:
            try:
                os.link(staged, path)
            except FileExistsError:
                require(read(path) == value, f"Different packed evidence already exists at {path}")
            except OSError as exc:
                if exc.errno not in (errno.EOPNOTSUPP, errno.ENOTSUP, errno.EPERM, errno.EXDEV, errno.ENOSYS):
                    raise
                # Some Drive/FUSE filesystems lack hard links. Exclusive creation
                # preserves independent exporters' results on the shared mount.
                try:
                    with path.open("x", encoding="utf-8") as stream:
                        stream.write(encoded)
                        stream.flush()
                        try:
                            os.fsync(stream.fileno())
                        except OSError as sync_error:
                            if sync_error.errno not in (errno.EINVAL, errno.ENOTSUP, errno.ENOSYS):
                                raise
                    require(read(path) == value, f"Packed evidence failed readback at {path}")
                except FileExistsError:
                    require(read(path) == value, f"Different packed evidence already exists at {path}")
        else:
            staged.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    pack = commands.add_parser("pack", help="Package a matched comparison with both original run protocols")
    pack.add_argument("comparison", type=Path)
    pack.add_argument("--original-run", type=Path, help="Optional original arm directory or run.json")
    pack.add_argument("--edited-run", type=Path, help="Optional edited arm directory or run.json")
    pack.add_argument("--saved-comparison", action="store_true", help="Archive saved comparator results and two run.jsons when raw trajectories are unavailable")
    pack.add_argument("--output", required=True, type=Path)
    agg = commands.add_parser("aggregate", help="Require all 50 official tasks from one comparison cohort")
    agg.add_argument("inputs", type=Path, nargs="*")
    agg.add_argument("--split", required=True, choices=("dev", "holdout"))
    agg.add_argument("--run-seed", required=True, type=int)
    agg.add_argument("--episodes-per-task", required=True, type=int)
    agg.add_argument("--edited-sha", required=True)
    agg.add_argument("--setting", default="demo_clean")
    agg.add_argument("--instruction-type", default="unseen")
    agg.add_argument("--purpose", choices=("auto", "screening", "pilot", "validation"), default="auto")
    agg.add_argument("--progress", action="store_true", help="Permit pending tasks with exit 0; invalid evidence always fails")
    agg.add_argument("--saved-comparisons", action="store_true", help="For raw JSON inputs, use saved paired evidence with the two run.jsons")
    agg.add_argument("--output", type=Path, help="Default is stdout")
    for command in (pack, agg):
        command.add_argument("--plan", type=Path, default=DEFAULT_PLAN, help="Manifest naming the pinned official 50 tasks")
    args = parser.parse_args()
    try:
        allowed = catalog(args.plan)
        if args.command == "pack":
            result = archive(args.comparison, args.original_run, args.edited_run, args.saved_comparison, allowed)
            write_result(args.output, result, immutable=True)
            return 0
        require(is_sha(args.edited_sha) and args.edited_sha != paired.SOURCE_SHA, "Supply a distinct edited SHA-256")
        require(1 <= args.episodes_per_task <= 100 and 0 <= args.run_seed <= 42948
                and (args.run_seed < 2) == (args.split == "dev"), "Invalid episode count, split or run seed")
        result, status = aggregate(args, allowed)
        write_result(args.output, result, immutable=False)
        return status
    except (OSError, KeyError, TypeError, AttributeError, ValueError) as exc:
        parser.exit(2, f"aggregate_shards: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
