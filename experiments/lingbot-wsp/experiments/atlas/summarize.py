#!/usr/bin/env python3
"""Audit committed LingBot-VLA RoboTwin Randomized baseline runs.

Supply one or more run directories from the same baseline protocol. The first
eligible run selects the protocol cohort. The report covers all 50 official
tasks, including tasks that have yet to be run. Use --quick for a live progress
check with provisional evidence counts.
"""

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import zlib


RUN_SCHEMA = "lingbot-failure-atlas-run-v1"
EPISODE_SCHEMA = "lingbot-failure-atlas-episode-v1"
CHECKPOINT_SHA = "12153da33b2712d1e17a35a334596f205bb95b6dcd6ad8725ef5d27d6d968752"
LINGBOT_REVISION = "fbf10a91df806cb8a5807f8fe1052dc7c6d1d3ef"
ROBOTWIN_REVISION = "13c3c47ff4312dd62484bcd51be034af55c062d1"
CATALOG_FILE = "task_config/_eval_step_limit.yml"
CATALOG_SHA = "41c62bd26184977bae45aee555edd0cc21de5cddf560c2595921fc23a1e3b551"
TASK_NAMES_SHA = "72f8b1d930f0a79554c6c2fcbd0d34747f697b79823851b37114b12d84992f83"
RANDOMIZED_CONFIG_SHA = "a5a371f17188f602ff611154efce5299836a01a5e16d4b0f9b4bdbf6c714eb89"
LINGBOT_DEPLOYMENT_DIGEST = "f5d3fb918db21e085071f37e3077f627e89069d8bb6b5bb6bec7682098788383"
MODEL_CONFIG_HASHES = {
    "config.json": "49eb50c482ef102ef39a524556414c7aedb4fb791a443b3b3280049882522437",
    "lingbotvla_cli.yaml": "ac7afeb1c71e31d5b5ba92fa600d783ea7eb339783d66d09ed1b12892645fb4c",
}
DEFAULT_CATALOG = Path(__file__).resolve().parents[1] / "phase3" / "official_shards.json"
EPISODES_PER_TASK = 100
RUN_SEED = 31
SEED_BLOCK_SIZE = 100_000
INITIAL_SEED = (RUN_SEED + 1) * SEED_BLOCK_SIZE
MAX_SEED = 2**32 - 1
UNKNOWN = "unclassified"
EXPECTED_PROTOCOL = {
    "schema_version": 1,
    "atlas_schema": RUN_SCHEMA,
    "atlas_purpose": "baseline",
    "evaluation_purpose": "baseline_atlas",
    "task_setting": "demo_randomized",
    "instruction_type": "unseen",
    "episodes_per_task": EPISODES_PER_TASK,
    "run_seed": RUN_SEED,
    "initial_candidate_seed": INITIAL_SEED,
    "checkpoint": "robbyant/lingbot-vla-4b-posttrain-robotwin",
    "checkpoint_revision_expected_on_server": "3e0c7c476bde3daaac00f79f3741a292a299f60a",
    "base_sha256": CHECKPOINT_SHA,
    "lingbot_git": LINGBOT_REVISION,
    "robotwin_git": ROBOTWIN_REVISION,
    "official_instruction_pool_size": 100,
    "policy_action_chunk_size": 50,
}
EPISODE_IDENTITY = ("task", "episode_index", "run_seed", "requested_seed", "actual_seed",
                    "setting", "instruction_type", "attempt_id", "official_success")
INPUT_HASH_KEYS = {"observation.images.cam_high", "observation.images.cam_left_wrist",
                   "observation.images.cam_right_wrist", "observation.state"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_object(path):
    def unique_fields(fields):
        obj = dict(fields)
        require(len(obj) == len(fields), "duplicate JSON field")
        return obj

    obj = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_fields)
    require(isinstance(obj, dict), "expected a JSON object")
    return obj


def digest_json(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def official_tasks(catalog):
    doc = read_object(catalog)
    require(doc["robotwin_revision"] == ROBOTWIN_REVISION and doc["catalog_sha256"] == CATALOG_SHA,
            "catalog does not match the pinned RoboTwin release")
    names = sorted(task for shard in doc["shards"] for task in shard["tasks"])
    ordered = "\n".join(names) + "\n"
    require(doc["tasks"] == len(names) == 50 and hashlib.sha256(ordered.encode()).hexdigest() == TASK_NAMES_SHA,
            "catalog does not contain the pinned 50 official tasks exactly once")
    return names


def integer(value, low, high):
    return type(value) is int and low <= value <= high


def is_sha256(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def run_protocol(root, official, *, development_seed=None):
    protocol = read_object(root / "run.json")["protocol"]
    expected = EXPECTED_PROTOCOL
    diagnostic = protocol.get("specialty_diagnostic")
    if development_seed is None:
        require(diagnostic is None, "diagnostic capture is separate from the official baseline cohort")
    else:
        require(integer(development_seed, 0, MAX_SEED // SEED_BLOCK_SIZE - 1) and development_seed != RUN_SEED,
                "development capture needs a valid seed block separate from the baseline")
        require(isinstance(diagnostic, str) and diagnostic.strip(), "missing development capture tag")
        expected = {**expected, "run_seed": development_seed,
                    "initial_candidate_seed": (development_seed + 1) * SEED_BLOCK_SIZE}
    mismatches = [key for key, value in expected.items() if protocol.get(key) != value]
    require(not mismatches, "unexpected protocol fields: " + ", ".join(mismatches))
    arm = protocol["arm"]
    require(arm.get("variant") == "original" and arm.get("model_sha256") == CHECKPOINT_SHA,
            "arm does not identify the original checkpoint")
    require(arm.get("config_sha256") == MODEL_CONFIG_HASHES and arm.get("pair_protocol") == "wsp-pair-v1",
            "unsupported policy configuration or flow-noise protocol")
    require(digest_json(protocol["lingbot_file_sha256"]) == LINGBOT_DEPLOYMENT_DIGEST,
            "LingBot deployment sources differ from the pinned release")
    names = protocol["tasks"]
    require(isinstance(names, list) and names and len(set(names)) == len(names) and set(names) <= official,
            "run must declare distinct official tasks")
    sources = protocol["robotwin_file_sha256"]
    require(sources.get(CATALOG_FILE) == CATALOG_SHA, "run lacks the pinned RoboTwin catalog hash")
    require(sources.get("task_config/demo_randomized.yml") == RANDOMIZED_CONFIG_SHA,
            "RoboTwin Randomized config differs from the pinned release")

    per_task_files = {task: (f"envs/{task}.py", f"description/task_instruction/{task}.json") for task in names}
    task_sources = {task: {name: sources[name] for name in files} for task, files in per_task_files.items()}
    require(all(is_sha256(value) for value in sources.values()), "malformed RoboTwin source hash")
    excluded_files = {name for files in per_task_files.values() for name in files}
    variable_fields = {"tasks", "robotwin_file_sha256"}
    comparable = {key: value for key, value in protocol.items() if key not in variable_fields}
    comparable["robotwin_common_file_sha256"] = {k: v for k, v in sources.items() if k not in excluded_files}
    return protocol, digest_json(comparable), task_sources


def receipt_status(root, protocol):
    path = root / "server-source.json"
    if not path.exists():
        return "missing"
    receipt = read_object(path)
    require(receipt.get("variant") == "original" and receipt.get("model_sha256") == CHECKPOINT_SHA,
            "archived policy receipt contradicts the original checkpoint identity")
    require(receipt.get("lingbot_commit") == LINGBOT_REVISION and receipt.get("policy_precision") == "bfloat16",
            "archived policy receipt identifies a different LingBot revision or precision")
    for field, expected in protocol["arm"].items():
        require(receipt.get(field) == expected, f"policy receipt mismatch for {field}")
    return "matched"


def audit_issue(problems, path, message):
    problems.append({"path": str(path), "issue": str(message)})


def inside_artifact(base, name, episode_directory):
    if not isinstance(name, str) or not name or Path(name).is_absolute():
        return None
    path = (base / name).resolve()
    if path.is_relative_to(episode_directory.resolve()) and path.is_file() and path.stat().st_size:
        return path
    return None


def is_number(value):
    return type(value) is int or (type(value) is float and math.isfinite(value))


def evidence_item(item, directory, steps, checked_physics):
    if not isinstance(item, dict) or not isinstance(item.get("observation"), str) or not item["observation"].strip():
        return None
    artifact = inside_artifact(directory, item.get("artifact"), directory)
    if artifact is None or artifact.name in {"atlas.json", "episode.json", "input.json"}:
        return None
    if artifact.suffix == ".gz" and artifact != checked_physics:
        return None
    anchors = {}
    if integer(item.get("timestep"), 0, steps - 1):
        anchors["timestep"] = item["timestep"]
    if integer(item.get("frame"), 0, MAX_SEED):
        anchors["frame"] = item["frame"]
    if is_number(item.get("time_s")) and item["time_s"] >= 0:
        anchors["time_s"] = item["time_s"]
    if not anchors:
        return None
    return {"artifact": str(artifact), "observation": item["observation"].strip(), **anchors}


class DigestReader:
    """Hash compressed bytes as gzip reads them during the trajectory audit."""

    def __init__(self, stream):
        self.stream = stream
        self.sha256 = hashlib.sha256()

    def read(self, size=-1):
        block = self.stream.read(size)
        self.sha256.update(block)
        return block


def physics_issue(path, initial, steps, expected_sha, quick):
    if path is None or not is_sha256(expected_sha):
        return "physics_artifact_or_digest_missing"
    try:
        with path.open("rb") as raw:
            reader = DigestReader(raw)
            with gzip.GzipFile(fileobj=reader) as stream:
                header = json.loads(stream.readline())
                if header.get("event") != "initial" or header.get("state") != initial:
                    return "physics_initial_record_mismatch"
                for timestep in range(1 if quick else steps):
                    line = stream.readline()
                    if not line:
                        return "physics_step_count_mismatch"
                    sample = json.loads(line)
                    if (sample.get("event") != "executed_action" or not integer(sample.get("timestep"), timestep, timestep)
                            or not isinstance(sample.get("state"), dict) or not sample["state"]):
                        return "physics_action_sample_mismatch"
                if not quick:
                    if stream.read(1):
                        return "physics_step_count_mismatch"
                    if reader.sha256.hexdigest() != expected_sha:
                        return "physics_sha256_mismatch"
    except (AttributeError, OSError, ValueError, EOFError, zlib.error):
        return "physics_artifact_unreadable"
    return None


def policy_query_valid(episode, query):
    if not isinstance(query, dict) or not isinstance(query.get("input_sha256"), dict) or not isinstance(query.get("noise"), dict):
        return False
    inputs = query["input_sha256"]
    noise = query["noise"]
    # Same first-chunk seed derivation as Phase 2's paired_eval.derived_seed.
    tag = f"wsp-pair-v1|flow|{episode['task']}|{episode['actual_seed']}|0".encode("ascii")
    expected_seed = int.from_bytes(hashlib.sha256(tag).digest()[:8], "big") & ((1 << 63) - 1)
    return (set(inputs) == INPUT_HASH_KEYS and all(is_sha256(value) for value in inputs.values())
            and inputs["observation.images.cam_high"] == episode.get("initial_head_rgb_sha256")
            and integer(noise.get("seed"), expected_seed, expected_seed) and is_sha256(noise.get("sha256"))
            and noise.get("shape") == [1, 50, 75] and noise.get("dtype") == "torch.bfloat16")


def audit_evidence(root, path, episode, receipt, quick):
    directory = path.parent
    gaps = []
    if receipt != "matched":
        gaps.append("server_source_receipt_missing")
    for artifact in ("trajectory", "video"):
        if inside_artifact(root, episode.get(artifact), directory) is None:
            gaps.append(f"{artifact}_missing")
    if not (is_number(episode.get("elapsed_s")) and episode["elapsed_s"] > 0
            and isinstance(episode.get("instruction"), str) and episode["instruction"].strip()
            and is_sha256(episode.get("initial_head_rgb_sha256"))
            and integer(episode.get("policy_queries"), 1, episode["timesteps"])):
        gaps.append("official_episode_metadata_incomplete")
    steps = episode["timesteps"]
    success = episode["official_success"]
    termination = "official_success" if success else (
        "official_step_limit" if steps == episode["step_limit"] else "official_other_termination"
    )
    raw = episode.get("atlas")
    companion = directory / "atlas.json"
    try:
        if companion.exists():
            separate = read_object(companion)
            require(raw is None or raw == separate, "inconsistent embedded and companion annotations")
            raw = separate
        if raw is None:
            gaps.append("atlas_annotation_missing")
        elif not isinstance(raw, dict) or raw.get("schema") != EPISODE_SCHEMA:
            gaps.append("atlas_annotation_schema")
        elif raw.get("termination_reason") != termination:
            gaps.append("termination_annotation_mismatch")
        elif raw.get("official_success") is not success or any(key in raw and raw[key] != episode.get(key) for key in EPISODE_IDENTITY):
            gaps.append("annotation_episode_identity_mismatch")
        else:
            telemetry = raw.get("telemetry")
            if not isinstance(telemetry, dict):
                telemetry = {}
            initial = telemetry.get("initial")
            checked_physics = None
            if (telemetry.get("status") == "complete" and integer(telemetry.get("recorded_steps"), steps, steps)
                    and integer(telemetry.get("failed_samples"), 0, 0) and isinstance(initial, dict) and initial):
                physics = inside_artifact(directory, telemetry.get("artifact"), directory)
                issue = physics_issue(physics, initial, steps, telemetry.get("sha256"), quick)
                if issue:
                    gaps.append(issue)
                else:
                    checked_physics = physics
            else:
                gaps.append("physics_samples_incomplete")
            keyframes = raw.get("keyframes")
            if not isinstance(keyframes, dict) or inside_artifact(directory, keyframes.get("artifact"), directory) is None:
                gaps.append("keyframes_missing")
            randomization = raw.get("realized_randomization")
            if not isinstance(randomization, dict) or not randomization:
                gaps.append("realized_randomization_missing")
            instruction = episode.get("instruction")
            if isinstance(instruction, str) and raw.get("instruction_sha256") != hashlib.sha256(instruction.encode()).hexdigest():
                gaps.append("instruction_sha256_mismatch")
            if not policy_query_valid(episode, raw.get("first_policy_query")):
                gaps.append("policy_noise_evidence_missing")
            label = {}
            if not success:
                proofs = raw.get("evidence")
                evidence = []
                if isinstance(proofs, list):
                    evidence = [proof for item in proofs if (proof := evidence_item(item, directory, steps, checked_physics))]
                keys = ("failure_stage", "failure_mode")
                if not isinstance(proofs, list) or any(key not in raw for key in keys):
                    gaps.append("failure_annotation_incomplete")
                for key in keys:
                    proposed = raw.get(key)
                    if isinstance(proposed, str) and proposed.strip().lower() not in {"", "unknown", UNKNOWN, "not_applicable"}:
                        if evidence:
                            label[key] = proposed.strip()
                        elif "failure_evidence_missing" not in gaps:
                            gaps.append("failure_evidence_missing")
                if evidence:
                    label["evidence"] = evidence
            return {"termination_reason": termination, "evidence_gaps": gaps, **label}
    except (OSError, ValueError, RuntimeError) as error:
        gaps.append(f"atlas_annotation_unreadable: {error}")
    return {"termination_reason": termination, "evidence_gaps": gaps}


def episode_rows(root, protocol, receipt, problems, quick):
    rows = []
    uncommitted = Counter()
    first_seed = protocol["initial_candidate_seed"]
    upper_seed = min(first_seed + SEED_BLOCK_SIZE - 1, MAX_SEED)
    for task in protocol["tasks"]:
        requested = first_seed
        index = 0
        for directory in sorted((root / task / "rollouts").glob("*")):
            if not directory.is_dir():
                continue
            path = directory / "episode.json"
            if not path.is_file():
                uncommitted[task] += 1
                continue
            try:
                episode = read_object(path)
                actual = episode["actual_seed"]
                require(episode["task"] == task and episode["setting"] == protocol["task_setting"]
                        and episode["instruction_type"] == protocol["instruction_type"]
                        and episode["run_seed"] == protocol["run_seed"], "episode and run identity differ")
                require(type(episode["official_success"]) is bool, "official_success must be a Boolean")
                require(integer(episode["episode_index"], 0, protocol["episodes_per_task"] - 1), "invalid episode index")
                require(integer(episode["requested_seed"], first_seed, upper_seed)
                        and integer(actual, episode["requested_seed"], upper_seed)
                        and actual - episode["requested_seed"] < 200, "invalid scene seed")
                require(integer(episode["step_limit"], 1, MAX_SEED)
                        and integer(episode["timesteps"], 1, episode["step_limit"]), "invalid step count or step limit")
                continuous = episode["episode_index"] == index and episode["requested_seed"] == requested
                if not continuous:
                    audit_issue(problems, path, "episode index or requested seed breaks the committed chain")
                index = episode["episode_index"] + 1
                requested = actual + 1
            except (KeyError, TypeError, ValueError, OSError) as error:
                audit_issue(problems, path, error)
                continue
            audited = audit_evidence(root, path, episode, receipt, quick)
            if not continuous:
                audited["evidence_gaps"].append("commit_chain_mismatch")
            rows.append({"task": task, "seed": actual, "episode": str(path),
                         "official_success": episode["official_success"], **audited})
    return rows, uncommitted


def iter_events(path, problems):
    if not path.is_file():
        return
    try:
        with path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    item = json.loads(line)
                    require(isinstance(item, dict), "event must be an object")
                except ValueError as error:
                    audit_issue(problems, f"{path}:{line_number}", error)
                    continue
                yield line_number, item
    except (OSError, UnicodeError) as error:
        audit_issue(problems, path, error)


def log_counts(root, problems):
    infrastructure = defaultdict(Counter)
    rejections = Counter()
    log = root / "infra_errors.jsonl"
    for line, event in iter_events(log, problems):
        if event.get("event") != "infrastructure_error" or not isinstance(event.get("stage"), str):
            audit_issue(problems, f"{log}:{line}", "unexpected infrastructure event")
            continue
        task = event.get("task") or "run_setup"
        if not isinstance(task, str):
            audit_issue(problems, f"{log}:{line}", "invalid infrastructure event task")
            continue
        infrastructure[task][event["stage"]] += 1
    for _, event in iter_events(root / "stages.jsonl", problems):
        if event.get("event") == "expert_rejected" and isinstance(event.get("task"), str):
            rejections[event["task"]] += 1
    return infrastructure, rejections


def deduplicate(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["seed"]].append(row)
    selected = []
    duplicates = []
    for seed, candidates in sorted(groups.items()):
        conflict = len({row["official_success"] for row in candidates}) > 1
        if not conflict:
            chosen = min(candidates, key=lambda row: (len(row["evidence_gaps"]), row["episode"]))
            selected.append(chosen)
        if len(candidates) > 1:
            duplicates.append({"seed": seed, "conflicting_official_results": conflict,
                               "counted_episode": None if conflict else chosen["episode"],
                               "commits": [{"episode": r["episode"], "official_success": r["official_success"]}
                                           for r in candidates]})
    return selected, duplicates


def wilson_interval(successes, total):
    if not total:
        return None
    z = 1.959963984540054
    rate = successes / total
    scale = 1 + z**2 / total
    center = (rate + z**2 / (2 * total)) / scale
    radius = z * math.sqrt(rate * (1 - rate) / total + z**2 / (4 * total**2)) / scale
    return [0.0 if not successes else center - radius, 1.0 if successes == total else center + radius]


def frequencies(failures, key):
    groups = defaultdict(list)
    for row in failures:
        groups[row.get(key, UNKNOWN)].append(row)
    return [{"label": label, "count": len(rows), "fraction_of_policy_failures": len(rows) / len(failures),
             "examples": [{"seed": row["seed"], "episode": row["episode"], "evidence": row.get("evidence", [])}
                          for row in rows[:3]]}
            for label, rows in sorted(groups.items(), key=lambda entry: (-len(entry[1]), entry[0]))]


def task_summary(commits, infrastructure, rejections, uncommitted, quick):
    rows, duplicates = deduplicate(commits)
    successes = sum(row["official_success"] for row in rows)
    failures = [row for row in rows if not row["official_success"]]
    incomplete = [{"seed": row["seed"], "episode": row["episode"], "issues": row["evidence_gaps"]}
                  for row in rows if row["evidence_gaps"]]
    prescreened = len(rows) - len(incomplete)
    valid = 0 if quick else prescreened
    return {
        "target": EPISODES_PER_TASK,
        "committed_results": len(commits),
        "committed_policy_failures": sum(not row["official_success"] for row in commits),
        "scored": len(rows),
        "successes": successes,
        "policy_failures": len(failures),
        "success_rate": successes / len(rows) if rows else None,
        "success_rate_wilson_95": wilson_interval(successes, len(rows)),
        "atlas_valid": valid,
        "provisional_atlas_valid": prescreened if quick else None,
        "missing_atlas_episodes": max(0, EPISODES_PER_TASK - valid),
        "extra_scored_episodes": max(0, len(rows) - EPISODES_PER_TASK),
        "infra_error_events": sum(infrastructure.values()),
        "infra_errors_by_stage": dict(infrastructure),
        "expert_rejection_events": rejections,
        "uncommitted_rollout_directories": uncommitted,
        "terminations": dict(Counter(row["termination_reason"] for row in rows)),
        "failure_stages": frequencies(failures, "failure_stage"),
        "failure_modes": frequencies(failures, "failure_mode"),
        "incomplete_evidence": incomplete,
        "duplicate_seeds": duplicates,
        "complete": valid == len(rows) == EPISODES_PER_TASK
        and not any(group["conflicting_official_results"] for group in duplicates),
    }


def summarize(roots, catalog, quick=False):
    names = official_tasks(catalog)
    official = set(names)
    cohort = None
    selected_sources = {}
    runs = []
    problems = []
    rows_by_task = defaultdict(list)
    infra_by_task = defaultdict(Counter)
    rejections = Counter()
    uncommitted = Counter()
    for root in dict.fromkeys(roots):
        run = {"directory": str(root), "included": False}
        runs.append(run)
        try:
            protocol, signature, task_sources = run_protocol(root, official)
            run.update({"cohort_sha256": signature, "protocol": protocol})
            require(cohort is None or cohort == signature, "incompatible baseline protocol cohort")
            require(all(sources == selected_sources.get(task, sources) for task, sources in task_sources.items()),
                    "per-task RoboTwin implementation or prompt source differs across runs")
            receipt = receipt_status(root, protocol)
        except (KeyError, AttributeError, OSError, TypeError, ValueError) as error:
            run["exclusion_reason"] = str(error)
            continue
        cohort = signature
        selected_sources.update(task_sources)
        run.update({"included": True, "checkpoint_receipt": receipt})
        rows, pending = episode_rows(root, protocol, receipt, problems, quick)
        infra, skips = log_counts(root, problems)
        for row in rows:
            rows_by_task[row["task"]].append(row)
        for task, counts in infra.items():
            infra_by_task[task].update(counts)
        rejections.update(skips)
        uncommitted.update(pending)
        run.update({"scored_commits": len(rows), "infra_error_events": sum(sum(c.values()) for c in infra.values()),
                    "expert_rejection_events": sum(skips.values()), "uncommitted_rollout_directories": sum(pending.values())})

    tasks = {task: task_summary(rows_by_task[task], infra_by_task[task], rejections[task], uncommitted[task], quick)
             for task in names}
    target = len(names) * EPISODES_PER_TASK
    missing = sum(row["missing_atlas_episodes"] for row in tasks.values())
    return {
        "schema": "lingbot-failure-atlas-summary-v1",
        "catalog_sha256": CATALOG_SHA,
        "cohort_sha256": cohort,
        "physics_audit": "header_and_first_action_only" if quick else "all_action_steps_and_compressed_sha256",
        "complete": not problems and all(row["complete"] for row in tasks.values()),
        "per_task_success_rate_method": "Official outcomes on distinct accepted scene seeds, with 95% Wilson intervals.",
        "failure_frequency_denominator": "Official policy failures, including episodes with unclassified failure evidence.",
        "coverage": {
            "task_target": len(names), "episodes_per_task_target": EPISODES_PER_TASK, "episode_target": target,
            "tasks_with_official_results": sum(row["scored"] > 0 for row in tasks.values()),
            "tasks_complete": sum(row["complete"] for row in tasks.values()),
            "official_scored_episodes": sum(row["scored"] for row in tasks.values()),
            "successes": sum(row["successes"] for row in tasks.values()),
            "policy_failures": sum(row["policy_failures"] for row in tasks.values()),
            "atlas_valid_episodes": sum(row["atlas_valid"] for row in tasks.values()),
            "provisional_atlas_valid_episodes": sum(row["provisional_atlas_valid"] for row in tasks.values()) if quick else None,
            "missing_atlas_episodes": missing,
            "extra_scored_episodes": sum(row["extra_scored_episodes"] for row in tasks.values()),
            "target_coverage": (target - missing) / target,
        },
        "infra_error_events": sum(sum(counts.values()) for counts in infra_by_task.values()),
        "infra_errors_outside_official_tasks": {task: dict(counts) for task, counts in infra_by_task.items() if task not in official},
        "expert_rejection_events": sum(rejections.values()),
        "integrity_issues": problems,
        "runs": runs,
        "per_task": tasks,
    }


def write_report(report, output):
    encoded = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if output is None:
        sys.stdout.write(encoded)
        return
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(encoded)
            stream.close()
            os.replace(temporary, output)
        finally:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dirs", type=Path, nargs="+")
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    parser.add_argument("--output", type=Path, help="Write JSON to this path instead of stdout")
    parser.add_argument("--quick", action="store_true", help="Use provisional evidence counts for live monitoring")
    parser.add_argument("--require-complete", action="store_true", help="Exit 1 if the 50 by 100 design is incomplete")
    args = parser.parse_args()
    if args.quick and args.require_complete:
        parser.error("--require-complete needs the full audit")
    roots = [path.resolve() for path in args.run_dirs]
    output = args.output.resolve() if args.output else None
    if output is not None:
        if output == args.catalog.resolve():
            parser.error("output path overlaps the official catalog")
        for root in roots:
            if output.is_relative_to(root):
                relative = output.relative_to(root)
                if len(relative.parts) != 1 or output.name in {"run.json", "summary.json", "server-source.json",
                                                               "infra_errors.jsonl", "stages.jsonl", ".evaluation.lock"}:
                    parser.error("output path overlaps run source records")
    try:
        report = summarize(roots, args.catalog, args.quick)
        write_report(report, output)
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    return int(args.require_complete and not report["complete"])


if __name__ == "__main__":
    raise SystemExit(main())
