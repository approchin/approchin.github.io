#!/usr/bin/env python3
"""Validate and lock four RoboTwin study splits without publishing their scenes.

The independent evaluator prepares the plan privately. Each split declares
official run_seed windows and lists expert-accepted scene receipts. Development
may reuse observed cases. Validation, held-out and regression must start with
unexposed cases. Supply all observed archives and any off-archive registry.

The official preflight adapter must record the effective seed and initial scene
fingerprints after the expert accepts it, before querying the policy. This tool
checks those receipts, locks the plan and verifies later evaluation records.
Use the help for each command and `template` for the expected inputs.

The initial observation fingerprint is SHA-256 of the canonical JSON map of
first input SHA-256 values (head RGB, both wrist RGBs and state), using the same
keys as `paired_query.input_sha256`. Keep the private receipts, plan and result
directory in the independent evaluator's process. Share the public commitment
and candidate lock hash with the editor. On a shared account this depends on
process-level custody, with owner-only modes on generated private files.

For a scored result, verify reads every logged policy query. It compares the
BF16 tensor digests on the full common prefix, then compares any extra prefix
shared by two or more longer arms. The receipt publishes aggregate counts.
"""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import sys
import tempfile

from summarize import (CHECKPOINT_SHA, DEFAULT_CATALOG, INPUT_HASH_KEYS, digest_json,
                       is_sha256, official_tasks, read_object, require)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase2"))
from paired_eval import PAIR_PROTOCOL, derived_seed


ROLES = ("development", "validation", "held_out", "regression")
PLAN = "wsp-phase3-split-plan-v1"
SCENE = "wsp-phase3-accepted-scene-v1"
OBSERVED = "wsp-phase3-observed-registry-v1"
LOCK = "wsp-phase3-private-manifest-v1"
PUBLIC = "wsp-phase3-public-commitment-v1"
CANDIDATES = "wsp-phase3-candidate-lock-v1"
LOCKED_RESULT = "wsp-phase3-locked-scene-run-v1"
FIRST_QUERY_GATE = "wsp-phase3-first-policy-request-v1"
CHUNK_SIZE = 50
WINDOW_SIZE = 100_000
ATLAS_WINDOW = 31
MAX_RUN_SEED = 42948
FINGERPRINTS = {"initial_head_rgb_sha256", "initial_observation_sha256", "initial_physics_sha256"}


def integer(value, low, high):
    return type(value) is int and low <= value <= high


def slug(value):
    return isinstance(value, str) and re.fullmatch(r"[a-z][a-z0-9_-]{0,79}", value) is not None


def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def file_digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def write_exclusive(path, data, mode=0o600):
    payload = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
            os.chmod(temporary, mode)
            stream.close()
            os.link(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def normalize_condition(raw):
    fields = {"setting", "instruction_type", "robotwin_revision", "task_config_sha256"}
    allowed = fields | {"randomized_texture_manifest_sha256"}
    require(isinstance(raw, dict) and fields <= raw.keys() <= allowed, "scene condition is incomplete")
    setting = raw["setting"]
    require(setting in {"demo_clean", "demo_randomized"}, "unknown official RoboTwin condition")
    require(raw["instruction_type"] in {"seen", "unseen"}, "unknown instruction pool")
    revision = raw["robotwin_revision"]
    require(isinstance(revision, str) and re.fullmatch(r"[0-9a-f]{40}", revision), "invalid RoboTwin revision")
    require(is_sha256(raw["task_config_sha256"]), "invalid task configuration digest")
    if "randomized_texture_manifest_sha256" in raw:
        require(is_sha256(raw["randomized_texture_manifest_sha256"]), "invalid texture manifest digest")
    return raw


def condition_from_run(protocol):
    setting = protocol["task_setting"]
    condition = {"setting": setting, "instruction_type": protocol["instruction_type"],
                 "robotwin_revision": protocol["robotwin_git"],
                 "task_config_sha256": protocol["robotwin_file_sha256"][f"task_config/{setting}.yml"]}
    texture = protocol.get("randomized_texture_manifest_sha256")
    if texture:
        condition["randomized_texture_manifest_sha256"] = texture
    return normalize_condition(condition)


def window(seed):
    return seed // WINDOW_SIZE - 1


def normalize_scene(raw, tasks, *, require_fingerprint=True):
    require(isinstance(raw, dict) and raw.get("task") in tasks, "scene task is missing or unofficial")
    condition = normalize_condition(raw["condition"])
    actual = raw.get("actual_seed")
    require(integer(actual, WINDOW_SIZE, 2**32 - 1) and window(actual) <= MAX_RUN_SEED,
            "effective scene seed is missing or outside an official seed window")
    requested = raw.get("requested_seed")
    if requested is not None or require_fingerprint:
        require(integer(requested, WINDOW_SIZE * (window(actual) + 1), actual) and actual - requested < 200,
                "effective scene seed differs from the official request/acceptance window")
    hashes = raw.get("fingerprints", {})
    require(isinstance(hashes, dict) and hashes.keys() <= FINGERPRINTS and all(is_sha256(x) for x in hashes.values()),
            "invalid initial scene fingerprints")
    if require_fingerprint:
        require("initial_head_rgb_sha256" in hashes, "scene needs the initial head RGB fingerprint")
    return {"task": raw["task"], "condition": condition, "requested_seed": requested, "actual_seed": actual,
            "fingerprints": hashes}


def exact_key(scene):
    return scene["task"], digest_json(scene["condition"]), scene["actual_seed"]


def leak_keys(scene):
    task = scene["task"]
    yield "task_and_seed", task, scene["actual_seed"]
    for source, checksum in scene["fingerprints"].items():
        yield source, task, checksum
        if source != "initial_head_rgb_sha256":
            yield source, "all_tasks", checksum


def first_query(directory, companion):
    if isinstance(companion.get("first_policy_query"), dict):
        return companion["first_policy_query"]
    path = directory / "trajectory.jsonl"
    if path.is_file():
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                if row.get("event") == "paired_query" and row.get("chunk_index") == 0:
                    return row
                if row.get("event") == "executed_action":
                    break
    return {}


def archive_scene(directory, task, condition, tasks, *, committed_only=False):
    commit = directory / "episode.json"
    metadata = commit if commit.is_file() or committed_only else directory / "input.json"
    if not metadata.is_file():
        return None
    episode = read_object(metadata)
    require(episode.get("task") == task and episode.get("setting") == condition["setting"]
            and episode.get("instruction_type") == condition["instruction_type"], "archive episode condition differs from its run")
    if committed_only:
        require(type(episode.get("official_success")) is bool, "evaluation episode lacks a committed official outcome")
    companion = read_object(directory / "atlas.json") if (directory / "atlas.json").is_file() else {}
    hashes = {}
    head = episode.get("initial_head_rgb_sha256")
    try:
        inputs = first_query(directory, companion).get("input_sha256")
    except json.JSONDecodeError:
        if committed_only:
            raise
        inputs = None
    if isinstance(inputs, dict) and set(inputs) == INPUT_HASH_KEYS and all(is_sha256(x) for x in inputs.values()):
        require(head is None or head == inputs["observation.images.cam_high"], "archive camera hashes disagree")
        head = inputs["observation.images.cam_high"]
        hashes["initial_observation_sha256"] = digest_json(inputs)
    if head is not None:
        hashes["initial_head_rgb_sha256"] = head
    initial = companion.get("telemetry", {}).get("initial", {})
    if isinstance(initial, dict) and initial.get("scene_rigid_entities") and initial.get("state"):
        physics = {key: initial[key] for key in ("scene_rigid_entities", "state")}
        hashes["initial_physics_sha256"] = digest_json(physics)
    row = {"task": task, "condition": condition, "requested_seed": episode.get("requested_seed"),
           "actual_seed": episode.get("actual_seed"), "fingerprints": hashes}
    return normalize_scene(row, tasks, require_fingerprint=committed_only)


def archive_runs(roots):
    files = set()
    for root in roots:
        require(root.is_dir(), "an archive root is missing")
        found = {path.resolve() for path in root.rglob("run.json")}
        require(found, "an archive root contains no run.json")
        files.update(found)
    return sorted(files)


def observed_registry(roots, registries, priors, tasks):
    # The sweep can populate any task in this window after the current audit.
    reserved = {(task, ATLAS_WINDOW) for task in tasks}
    scene_keys = set()
    source_counts = Counter()
    for file in archive_runs(roots):
        protocol = read_object(file)["protocol"]
        condition = condition_from_run(protocol)
        names = protocol["tasks"]
        run_seed = protocol["run_seed"]
        require(integer(run_seed, 0, MAX_RUN_SEED) and set(names) <= tasks, "invalid archived run plan")
        for task in names:
            reserved.add((task, run_seed))
            for directory in (file.parent / task / "rollouts").glob("*"):
                scene = archive_scene(directory, task, condition, tasks)
                if scene:
                    require(window(scene["actual_seed"]) == run_seed, "archived effective seed differs from its run window")
                    scene_keys.update(leak_keys(scene))
                    source_counts["archived_scene_records"] += 1
    for path in registries:
        doc = read_object(path)
        require(doc.get("schema") == OBSERVED, "unknown observed-scene registry format")
        for raw in doc["scenes"]:
            scene = normalize_scene(raw, tasks, require_fingerprint=False)
            scene_keys.update(leak_keys(scene))
            source_counts["other_observed_records"] += 1
        for entry in doc["reserved_run_seeds"]:
            task, run_seed = entry["task"], entry["run_seed"]
            require(task in tasks and integer(run_seed, 0, MAX_RUN_SEED), "invalid reserved scene window")
            reserved.add((task, run_seed))
    for path in priors:
        prior = read_object(path)
        require(prior.get("schema") == LOCK, "prior study requires its private manifest")
        for role in ROLES:
            split = prior["splits"][role]
            for raw in split["scenes"]:
                scene = normalize_scene(raw, tasks)
                scene_keys.update(leak_keys(scene))
                source_counts["prior_study_scene_records"] += 1
                reserved.add((scene["task"], window(scene["actual_seed"])))
    return reserved, scene_keys, dict(source_counts)


def load_plan(path, tasks):
    raw = read_object(path)
    require(raw.get("schema") == PLAN and slug(raw.get("study_id")), "invalid study plan schema or identifier")
    require(set(raw["splits"]) == set(ROLES), "plan must define development, validation, held_out and regression")
    splits = {}
    for role in ROLES:
        selection = raw["splits"][role]
        seeds = selection["run_seeds"]
        require(isinstance(seeds, list) and seeds and all(integer(seed, 0, MAX_RUN_SEED) for seed in seeds)
                and len(seeds) == len(set(seeds)), f"{role} needs distinct official run_seed windows")
        receipts = selection["accepted_scene_receipts"]
        require(isinstance(receipts, list) and receipts, f"{role} needs official accepted scene receipts")
        scenes = []
        for name in receipts:
            receipt_path = path.parent / name
            content = receipt_path.read_bytes()
            receipt = json.loads(content)
            require(receipt.get("schema") == SCENE and receipt.get("expert_accepted") is True,
                    f"{role} needs a receipt from official expert acceptance")
            policy_calls = receipt.get("policy_calls")
            require(integer(policy_calls, 0, 2**32 - 1) and (role == "development" or policy_calls == 0),
                    f"{role} requires unqueried expert preflight scenes")
            scene = normalize_scene(receipt, tasks)
            require(window(scene["actual_seed"]) in seeds, f"{role} accepted scene falls outside its reserved seed windows")
            if role != "development":
                require("initial_observation_sha256" in scene["fingerprints"], f"{role} needs all three cameras and state hashed")
            scenes.append({**scene, "expert_receipt_sha256": hashlib.sha256(content).hexdigest()})
        splits[role] = {"run_seeds": sorted(seeds), "scenes": sorted(scenes, key=exact_key)}
    return raw["study_id"], splits


def audit_splits(splits, observed, *, check_roles=ROLES[1:]):
    reserved, observed_keys, _ = observed
    namespaces = set()
    selected = set()
    for role in ROLES:
        split = splits[role]
        for seed_window in split["run_seeds"]:
            require(seed_window not in namespaces, "split run_seed windows overlap")
            namespaces.add(seed_window)
        role_keys = set()
        for scene in split["scenes"]:
            scene_keys = set(leak_keys(scene))
            require(not scene_keys & role_keys, f"{role} repeats an effective seed or scene fingerprint")
            require(not scene_keys & selected, f"{role} shares effective seeds or scene fingerprints with another split")
            role_keys.update(scene_keys)
            if role in check_roles:
                require((scene["task"], window(scene["actual_seed"])) not in reserved,
                        f"{role} overlaps a reserved benchmark, observed or prior-study seed window")
                require(not scene_keys & observed_keys, f"{role} reuses an observed scene seed or fingerprint")
        selected.update(role_keys)


def public_receipt(private):
    require(private.get("schema") == LOCK and is_sha256(private.get("nonce")), "invalid evaluator manifest")
    return {"schema": PUBLIC, "study_id": private["study_id"], "locked_utc": private["locked_utc"],
            "commitment_sha256": digest_json(private),
            "case_counts": {role: len(private["splits"][role]["scenes"]) for role in ROLES}}


def read_locked(private_path, public_path):
    private = read_object(private_path)
    receipt = public_receipt(private)
    require(receipt == read_object(public_path), "evaluator manifest does not match the public commitment")
    return private, receipt


def candidate_lock_path(private_path):
    return private_path.with_name(f"{private_path.stem}.candidate-lock.json")


def arms_valid(arms):
    return (isinstance(arms, dict) and len(arms) >= 2 and arms.get("original") == CHECKPOINT_SHA
            and all(slug(name) and is_sha256(checksum) for name, checksum in arms.items())
            and len(set(arms.values())) >= 2)


def read_candidate_lock(path, receipt):
    lock = read_object(path)
    require(lock.get("schema") == CANDIDATES and lock.get("study_id") == receipt["study_id"]
            and lock.get("commitment_sha256") == receipt["commitment_sha256"] and arms_valid(lock.get("arms"))
            and is_sha256(lock.get("analysis_plan_sha256")), "evaluation requires a matching frozen candidate lock")
    return lock


def trajectory_queries(root, path, scene):
    episode = read_object(path)
    steps, step_limit = episode.get("timesteps"), episode.get("step_limit")
    require(integer(step_limit, 1, 2**32 - 1) and integer(steps, 1, step_limit), "invalid committed step count")
    expected_queries = (steps + CHUNK_SIZE - 1) // CHUNK_SIZE
    require(integer(episode.get("policy_queries"), expected_queries, expected_queries),
            "committed episode does not declare the official number of policy queries")
    trace = path.parent / "trajectory.jsonl"
    require(episode.get("trajectory") == str(trace.relative_to(root)) and trace.resolve().parent == path.parent.resolve(),
            "committed trajectory is outside its locked rollout")

    queries = []
    actions = 0
    chunks = 0
    with trace.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            kind = row.get("event")
            if kind == "paired_query":
                index = len(queries)
                require(index == chunks and integer(row.get("chunk_index"), index, index),
                        "paired policy query chunks are repeated, skipped or out of order")
                require(actions == index * CHUNK_SIZE and integer(row.get("timestep"), actions, actions) and actions < steps,
                        "paired policy query timestep does not match executed actions")
                noise = row.get("noise")
                seed = derived_seed("flow", scene["task"], scene["actual_seed"], index)
                require(isinstance(noise, dict) and integer(noise.get("seed"), seed, seed),
                        "paired policy query uses an unexpected flow seed")
                shape = noise.get("shape")
                require(isinstance(shape, list) and shape == [1, CHUNK_SIZE, 75] and all(type(x) is int for x in shape)
                        and noise.get("dtype") == "torch.bfloat16" and is_sha256(noise.get("sha256")),
                        "paired policy query is missing valid BF16 tensor digest evidence")
                inputs = row.get("input_sha256")
                require(isinstance(inputs, dict) and set(inputs) == INPUT_HASH_KEYS and all(is_sha256(x) for x in inputs.values()),
                        "paired policy query lacks input fingerprints")
                queries.append(row)
            elif kind == "policy_chunk":
                require(len(queries) == chunks + 1 and integer(row.get("chunk_index"), chunks, chunks)
                        and integer(row.get("timestep"), actions, actions)
                        and integer(row.get("actions_returned"), CHUNK_SIZE, CHUNK_SIZE),
                        "executed policy chunk lacks its matching paired query")
                chunks += 1
            elif kind == "executed_action":
                require(chunks == actions // CHUNK_SIZE + 1 and integer(row.get("timestep"), actions, actions)
                        and integer(row.get("chunk_index"), chunks - 1, chunks - 1) and actions < steps,
                        "executed action sequence disagrees with its paired policy queries")
                actions += 1
    require(len(queries) == chunks == expected_queries and actions == steps,
            "committed episode is missing its first or later paired policy query or action records")
    return episode, queries


def audit_first_query(path, episode, protocol, arm, plan, queries):
    first = queries[0]
    inputs = first["input_sha256"]
    fingerprints = plan["fingerprints"]
    require(digest_json(inputs) == fingerprints.get("initial_observation_sha256")
            and inputs["observation.images.cam_high"] == fingerprints["initial_head_rgb_sha256"],
            "first actual policy query differs from the locked scene fingerprints")
    gate = read_object(path.parent / "first-query-gate.json")
    instruction = episode.get("instruction")
    require(isinstance(instruction, str) and instruction.strip(), "committed episode lacks its locked instruction")
    expected = {"schema": FIRST_QUERY_GATE, "task": plan["task"], "actual_seed": plan["actual_seed"],
                "setup_episode_index": protocol["setup_episode_index"], "initial_input_sha256": inputs,
                "instruction_sha256": hashlib.sha256(instruction.encode()).hexdigest(), "first_chunk_flow_seed": first["noise"]["seed"],
                "expert_receipt_sha256": plan["expert_receipt_sha256"], "candidate_lock_sha256": protocol["candidate_lock_sha256"],
                "variant": arm["variant"], "model_sha256": arm["model_sha256"]}
    require(gate == expected, "first actual policy query disagrees with its locked evaluator gate")


def compare_noise_prefixes(by_arm, keys):
    total = Counter()
    extra = Counter()
    all_arm_prefix = shared = unmatched = 0
    for key in keys:
        sequences = {arm: logged[key] for arm, logged in by_arm.items()}
        common = min(map(len, sequences.values()))
        all_arm_prefix += common
        for arm, seq in sequences.items():
            total[arm] += len(seq)
            extra[arm] += len(seq) - common
        for chunk in range(max(map(len, sequences.values()))):
            digests = [seq[chunk] for seq in sequences.values() if chunk < len(seq)]
            require(all(checksum == digests[0] for checksum in digests), "shared queries have different BF16 noise tensor digests")
            shared += len(digests) >= 2
            unmatched += len(digests) == 1
    return {"all_arm_common_prefix_queries": all_arm_prefix, "shared_scene_queries_compared": shared,
            "unmatched_scene_queries": unmatched, "queries_by_arm": dict(total),
            "extra_queries_beyond_all_arm_prefix_by_arm": dict(extra)}


def verify_results(roots, private, arms, role, tasks, *, candidate_lock_sha256=None, observed=None):
    require(role in {"held_out", "regression"} and arms_valid(arms), "verification requires a frozen test split and model arms")
    audit_splits(private["splits"], observed if observed is not None else observed_registry([], [], [], tasks),
                 check_roles=("held_out", "regression"))
    expected = {exact_key(scene): scene for scene in private["splits"][role]["scenes"]}
    require(expected, "verification requires locked scenes")
    study_sha = digest_json(private)
    seen = {arm: {} for arm in arms}
    audited_episodes = set()
    for file in archive_runs(roots):
        protocol = read_object(file)["protocol"]
        run_lock = protocol.get("candidate_lock_sha256")
        require(protocol.get("locked_scene_schema") == LOCKED_RESULT and protocol.get("split") == role
                and protocol.get("study_commitment_sha256") == study_sha and is_sha256(run_lock)
                and (candidate_lock_sha256 is None or run_lock == candidate_lock_sha256),
                "scored run belongs to a different study, split or candidate lock")
        candidate_lock_sha256 = run_lock
        arm = protocol["arm"]
        variant = arm["variant"]
        require(variant in arms and arm.get("model_sha256") == arms[variant] and arm.get("pair_protocol") == PAIR_PROTOCOL
                and integer(protocol.get("policy_action_chunk_size"), CHUNK_SIZE, CHUNK_SIZE),
                "evaluation uses an unfrozen model arm or differs from the paired chunk protocol")
        server = read_object(file.parent / "server-source.json")
        require(server.get("variant") == variant and server.get("model_sha256") == arms[variant],
                "evaluation server receipt disagrees with its frozen model arm")
        condition = condition_from_run(protocol)
        for path in file.parent.glob("*/rollouts/*/episode.json"):
            task = path.parent.parent.parent.name
            require(task in protocol["tasks"], "evaluation contains a scored episode outside its declared tasks")
            scene = archive_scene(path.parent, task, condition, tasks, committed_only=True)
            key = exact_key(scene)
            require(window(scene["actual_seed"]) == protocol.get("run_seed")
                    and scene["requested_seed"] == scene["actual_seed"] == protocol.get("initial_candidate_seed"),
                    "evaluation advanced beyond its locked effective seed")
            require(key in expected, "evaluation committed an unplanned effective seed or condition")
            plan = expected[key]
            require(protocol.get("expert_receipt_sha256") == plan["expert_receipt_sha256"],
                    "scored scene does not identify its locked expert precheck")
            require(key not in seen[variant], "evaluation arm committed duplicate effective seeds")
            require(all(scene["fingerprints"].get(field) == value for field, value in plan["fingerprints"].items()),
                    "evaluation initial scene fingerprints differ from the plan")
            episode, queries = trajectory_queries(file.parent, path, scene)
            audit_first_query(path, episode, protocol, arm, plan, queries)
            seen[variant][key] = [row["noise"]["sha256"] for row in queries]
            audited_episodes.add(path.resolve())
    require(all(path.resolve() in audited_episodes for root in roots for path in root.rglob("episode.json")),
            "evaluation contains scored records outside its locked runs")
    require(all(expected.keys() == results.keys() for results in seen.values()), "evaluation misses frozen scenes or model arms")
    return {"verified": True, "split": role, "scenes_per_arm": len(expected), "arm_count": len(arms),
            "noise_audit": compare_noise_prefixes(seen, expected)}


def output(data):
    print(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False))


def add_observed_options(parser):
    parser.add_argument("--observed-root", action="append", default=[], type=Path,
                        help="Prior observed run or archive directory; repeat to cover all known records")
    parser.add_argument("--observed-registry", action="append", default=[], type=Path,
                        help="Add observations from diagnosis/replay outside run journals")
    parser.add_argument("--prior-private", action="append", default=[], type=Path,
                        help="Reserve earlier studies' private scenes for the independent evaluator")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    commands = parser.add_subparsers(dest="command", required=True)
    template = commands.add_parser("template", help="Print an empty private schema template")
    template.add_argument("kind", choices=("plan", "accepted_scene", "observed"))
    lock = commands.add_parser("lock", help="Audit the private plan and write its salted public commitment")
    lock.add_argument("--plan", required=True, type=Path)
    add_observed_options(lock)
    freeze = commands.add_parser("freeze", help="Bind candidate and control checkpoint hashes before evaluation")
    freeze.add_argument("--arms", required=True, type=Path, help="JSON mapping server variant names to model SHA-256")
    freeze.add_argument("--analysis-plan", required=True, type=Path)
    add_observed_options(freeze)
    verify = commands.add_parser("verify", help="Verify a lock or paired evaluation without printing test scenes")
    verify.add_argument("--result-root", action="append", default=[], type=Path)
    verify.add_argument("--expect-candidate-lock", help="Candidate SHA-256 recorded independently at freeze time")
    verify.add_argument("--split", choices=("held_out", "regression"), default="held_out")
    add_observed_options(verify)
    for command in (lock, freeze, verify):
        command.add_argument("--private", required=True, type=Path)
        command.add_argument("--public", required=True, type=Path)
    return parser, parser.parse_args()


def template(kind):
    if kind == "accepted_scene":
        return {"schema": SCENE, "task": None, "condition": {"setting": "demo_randomized", "instruction_type": "unseen",
                "robotwin_revision": None, "task_config_sha256": None}, "requested_seed": None, "actual_seed": None,
                "expert_accepted": None, "policy_calls": None,
                "fingerprints": {"initial_head_rgb_sha256": None, "initial_observation_sha256": None}}
    if kind == "observed":
        return {"schema": OBSERVED, "scenes": [], "reserved_run_seeds": []}
    return {"schema": PLAN, "study_id": None, "splits": {
        role: {"run_seeds": [], "accepted_scene_receipts": []} for role in ROLES}}


def main():
    parser, args = parse_args()
    if args.command == "template":
        output(template(args.kind))
        return 0
    try:
        tasks = set(official_tasks(args.catalog))
        private_path, public_path = args.private.resolve(), args.public.resolve()
        require(private_path != public_path, "use separate private and public receipt files")
        if args.command in {"lock", "freeze"}:
            require(args.observed_root or args.observed_registry or args.prior_private,
                    "provide an observed archive or an explicit observed-scene registry")
            observed = observed_registry(args.observed_root, args.observed_registry, args.prior_private, tasks)
        if args.command == "lock":
            study, splits = load_plan(args.plan.resolve(), tasks)
            audit_splits(splits, observed)
            contents = {"schema": LOCK, "study_id": study, "splits": splits, "observed_source_counts": observed[2],
                        "exclusion_index_sha256": digest_json([sorted(observed[0]), sorted(observed[1])])}
            if private_path.exists():
                private = read_object(private_path)
                require(all(private.get(key) == value for key, value in contents.items()),
                        "the existing private manifest has a different plan or exclusion inventory")
            else:
                require(not public_path.exists(), "a public commitment exists without the matching evaluator manifest")
                private = {**contents, "locked_utc": timestamp(), "nonce": secrets.token_hex(32)}
                write_exclusive(private_path, private)
            receipt = public_receipt(private)
            if public_path.exists():
                require(read_object(public_path) == receipt, "the existing public receipt differs from the evaluator manifest")
            else:
                write_exclusive(public_path, receipt, 0o644)
            output(receipt)
            return 0
        private, receipt = read_locked(private_path, public_path)
        lock_path = candidate_lock_path(private_path)
        if args.command == "freeze":
            audit_splits(private["splits"], observed, check_roles=("held_out", "regression"))
            arms = read_object(args.arms)
            require(arms_valid(arms), "freeze the original and distinct candidate/control checkpoint hashes")
            contents = {"schema": CANDIDATES, "study_id": receipt["study_id"],
                        "commitment_sha256": receipt["commitment_sha256"], "arms": arms,
                        "analysis_plan_sha256": file_digest(args.analysis_plan)}
            if lock_path.exists():
                candidate_lock = read_candidate_lock(lock_path, receipt)
                require(all(candidate_lock.get(key) == value for key, value in contents.items()),
                        "candidate arms or analysis rules for this study have already been frozen")
            else:
                candidate_lock = {**contents, "frozen_utc": timestamp()}
                write_exclusive(lock_path, candidate_lock)
            output({**candidate_lock, "candidate_lock_sha256": digest_json(candidate_lock)})
            return 0
        latest_observed = observed_registry(args.observed_root, args.observed_registry, args.prior_private, tasks)
        if not args.result_root and args.expect_candidate_lock is None:
            audit_splits(private["splits"], latest_observed, check_roles=("held_out", "regression"))
            output({**receipt, "verified": True, "candidate_lock_present": lock_path.is_file()})
            return 0
        require(is_sha256(args.expect_candidate_lock), "provide the independently recorded candidate lock hash")
        candidate_lock = read_candidate_lock(lock_path, receipt)
        require(digest_json(candidate_lock) == args.expect_candidate_lock, "the candidate lock differs from the recorded hash")
        if args.result_root:
            result = verify_results(args.result_root, private, candidate_lock["arms"], args.split, tasks,
                                    candidate_lock_sha256=args.expect_candidate_lock, observed=latest_observed)
        else:
            audit_splits(private["splits"], latest_observed, check_roles=("held_out", "regression"))
            result = {**receipt, "verified": True, "candidate_lock_verified": True}
        output({**result, "candidate_lock_sha256": args.expect_candidate_lock})
        return 0
    except (AttributeError, KeyError, OSError, TypeError, json.JSONDecodeError):
        parser.exit(2, "Split audit failed because input or output files could not be processed.\n")
    except ValueError as error:
        parser.exit(2, f"Split audit failed. {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
