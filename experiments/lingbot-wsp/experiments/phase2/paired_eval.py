"""Run the Phase 1 RoboTwin adapter with paired prompts, flow noise and checkpoint receipts."""

import argparse
from collections import Counter
import hashlib
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys


SOURCE_SHA = "12153da33b2712d1e17a35a334596f205bb95b6dcd6ad8725ef5d27d6d968752"
CONFIG_HASHES = {
    "config.json": "49eb50c482ef102ef39a524556414c7aedb4fb791a443b3b3280049882522437",
    "lingbotvla_cli.yaml": "ac7afeb1c71e31d5b5ba92fa600d783ea7eb339783d66d09ed1b12892645fb4c",
}
CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
PAIR_PROTOCOL = "wsp-pair-v1"
CATALOG_PATH = "task_config/_eval_step_limit.yml"
CATALOG_SHA = "41c62bd26184977bae45aee555edd0cc21de5cddf560c2595921fc23a1e3b551"
TASK_NAMES_SHA = "72f8b1d930f0a79554c6c2fcbd0d34747f697b79823851b37114b12d84992f83"
OLD_RUNNER_SHA = "5dd397192472c4c5389484e41c742821690e9e2253133bedabe22aea0c4cbda0"
OLD_REPLAY_SHA = "754dabab285f4061e9a983403ad357a5719151c8a2e6a4fd57e3ea0492e39b7e"


def hash_file(path):
    h = hashlib.sha256()
    with path.open("rb") as data:
        for block in iter(lambda: data.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def derived_seed(kind, task, scene, chunk=0):
    data = f"{PAIR_PROTOCOL}|{kind}|{task}|{scene}|{chunk}".encode("ascii")
    return int.from_bytes(hashlib.sha256(data).digest()[:8], "big") & ((1 << 63) - 1)


def artifact_identity(variant, expected):
    core = hashlib.sha256()
    for fn in (derived_seed, serve, bell_geometry, paired_env_class, query_hook):
        core.update(inspect.getsource(fn).encode() + b"\0")
    return {
        "variant": variant,
        "model_sha256": expected,
        "config_sha256": CONFIG_HASHES,
        "pair_protocol": PAIR_PROTOCOL,
        "paired_runner_sha256": hash_file(Path(__file__)),
        "replay_core_sha256": core.hexdigest(),
    }


def serve(args):
    import torch

    checkpoint = args.checkpoint_dir.resolve(strict=True)
    weights = checkpoint / "model.safetensors"
    if set(checkpoint.glob("*.safetensors")) != {weights}:
        raise ValueError("The release loader merges every *.safetensors in the model directory. Supply one complete file.")
    for name, expected in {"model.safetensors": args.expected_sha, **CONFIG_HASHES}.items():
        actual = hash_file(checkpoint / name)
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch for {name}: {actual} != {expected}")
    root = args.lingbot_root.resolve(strict=True)
    os.chdir(root)
    sys.path.insert(0, str(root))
    from deploy.lingbot_robotwin_policy_rep import QwenPiServer
    from deploy.websocket_policy_server import WebsocketPolicyServer

    original = QwenPiServer(str(checkpoint), use_length=50, chunk_ret=True)
    device = torch.cuda.current_device()

    class PairedPolicy:
        def infer(self, observation):
            if observation.get("reset"):
                return original.infer(observation)
            seed = observation.pop("wsp_noise_seed")
            captured = {}

            def record_initial_noise(_module, inputs):
                if not captured:
                    initial = inputs[0].detach().contiguous()
                    data = initial.view(torch.uint8).cpu().numpy()
                    captured["sha256"] = hashlib.sha256(data.tobytes()).hexdigest()
                    captured["shape"] = list(initial.shape)
                    captured["dtype"] = str(initial.dtype)

            # In the pinned _rep release sample_actions draws Torch noise, then passes
            # x_t to action_in_proj before the first Euler update. Observe that exact tensor.
            handle = original.vla.model.action_in_proj.register_forward_pre_hook(record_initial_noise)
            try:
                with torch.random.fork_rng(devices=[device]):
                    torch.manual_seed(seed)
                    result = original.infer(observation)
            finally:
                handle.remove()
            if captured.get("shape") != [1, 50, 75] or captured.get("dtype") != "torch.bfloat16":
                raise RuntimeError(f"Missing expected initial BF16 flow noise: {captured}")
            result["wsp_noise"] = {"seed": seed, **captured}
            return result

    metadata = {
        **artifact_identity(args.variant, args.expected_sha),
        "resolved_checkpoint": str(checkpoint),
        "model_bytes": weights.stat().st_size,
        "gpu_name": torch.cuda.get_device_name(device),
        "gpu_uuid": str(getattr(torch.cuda.get_device_properties(device), "uuid", "")),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "policy_precision": "bfloat16",
        "lingbot_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    }
    print(json.dumps(metadata), flush=True)
    WebsocketPolicyServer(PairedPolicy(), host="127.0.0.1", port=args.port, metadata=metadata).serve_forever()


def load_phase1(path):
    spec = importlib.util.spec_from_file_location("wsp_phase1_reference", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def all_official(names):
    content = "\n".join(sorted(names)) + "\n"
    return hashlib.sha256(content.encode()).hexdigest() == TASK_NAMES_SHA


def task_catalog(robotwin_root):
    path = robotwin_root / CATALOG_PATH
    if hash_file(path) != CATALOG_SHA:
        raise ValueError(f"Unexpected official task catalog in {path}")
    entries = re.findall(r"^([a-z][a-z0-9_]*):[ \t]*([0-9]+)[ \t]*$", path.read_text(), re.MULTILINE)
    tasks = {name: int(limit) for name, limit in entries}
    if len(tasks) != 50 or not all_official(tasks):
        raise ValueError("The pinned RoboTwin catalog must contain the 50 official task names")
    return tasks


def select_tasks(raw, catalog):
    if raw == "all":
        return list(catalog)
    names = [item.strip() for item in raw.split(",")]
    if len(set(names)) != len(names) or not set(names) <= set(catalog):
        raise ValueError(f"Invalid or repeated task name(s): {raw!r}")
    return [name for name in catalog if name in names]


def purpose(requested, episodes):
    if episodes <= 2:
        return "screening"
    return "pilot" if requested == "auto" else requested


def bell_geometry(env):
    import numpy as np

    target = np.asarray(env.bell.get_contact_point(0)[:3], dtype=float)
    side = "left" if env.bell.get_pose().p[0] < 0 else "right"
    tcp_pose = getattr(env.robot, f"get_{side}_tcp_pose")()
    tcp = np.asarray(tcp_pose[:3], dtype=float)
    contacts = np.asarray(env.get_gripper_actor_contact_position("050_bell"), dtype=float).reshape(-1, 3)
    closest = None
    if len(contacts):
        diffs = contacts - target
        # Normalized by the official per-coordinate contact window, in world metres.
        distances = np.max(np.abs(diffs) / [0.025, 0.025, 0.03], axis=1)
        closest = diffs[np.argmin(distances)].tolist()
    return {
        "active_arm": side,
        "bell_top_world_m": target.tolist(),
        "tcp_world_m": tcp.tolist(),
        "tcp_minus_bell_top_m": (tcp - target).tolist(),
        "contact_points": len(contacts),
        "closest_contact_minus_bell_top_m": closest,
    }


def paired_env_class(reference):
    class PairedEnv(reference.TracedEnv):
        def setup_demo(self, now_ep_num, seed, **config):
            # RoboTwin seeds its NumPy and Torch RNG here. Its instruction generator
            # additionally shuffles templates and chooses descriptions using Python random.
            random.seed(derived_seed("scene-python", self.task, seed))
            return super().setup_demo(now_ep_num, seed, **config)

        def log_step(self, record):
            if self.task == "click_bell" and record["event"] in ("executed_action", "paired_query"):
                try:
                    record["bell_geometry"] = bell_geometry(self.env)
                except Exception as exc:
                    record["bell_geometry_error"] = f"{type(exc).__name__}: {exc}"
            super().log_step(record)

    return PairedEnv


def query_hook(reference, save_observations):
    import numpy as np

    def evaluate(env, connection, observation):
        seed = derived_seed("flow", env.task, env.seed, env.chunk_index)

        class ChunkConnection:
            def infer(self, request):
                # The unmodified Phase 1 adapter produced this request from the
                # official observation. The server removes the seed before preprocessing.
                response = connection.infer({**request, "wsp_noise_seed": seed})
                noise = response["wsp_noise"]
                if noise["seed"] != seed or not re.fullmatch(r"[0-9a-f]{64}", noise["sha256"]):
                    raise RuntimeError("Policy response did not acknowledge the expected flow noise")
                row = {
                    "event": "paired_query", "chunk_index": env.chunk_index,
                    "timestep": env.take_action_cnt, "noise": noise,
                    "input_sha256": {
                        key: hashlib.sha256(np.asarray(request[key]).tobytes()).hexdigest()
                        for key in [*("observation.images." + cam for cam in CAMERAS), "observation.state"]
                    },
                }
                if save_observations:
                    directory = env.directory / "observations"
                    directory.mkdir(exist_ok=True)
                    output = directory / f"chunk_{env.chunk_index:03d}.npz"
                    partial = output.with_suffix(".tmp")
                    with partial.open("wb") as data:
                        np.savez_compressed(
                            data, **{cam: request["observation.images." + cam] for cam in CAMERAS},
                            state=request["observation.state"], task=np.array(request["task"]),
                            actual_seed=env.seed, chunk_index=env.chunk_index, noise_seed=seed,
                            action=response["action"],
                        )
                    partial.replace(output)
                    row["saved_observation"] = str(output.relative_to(env.directory))
                env.log_step(row)
                return response

        reference.evaluate_chunk(env, ChunkConnection(), observation)

    return evaluate


def evaluate(args):
    ref = load_phase1(args.phase1_runner)
    args.lingbot_root = args.lingbot_root.resolve()
    args.robotwin_root = args.robotwin_root.resolve()
    args.output_dir = args.output_dir.resolve()
    catalog = task_catalog(args.robotwin_root)
    args.tasks = select_tasks(args.requested_tasks, catalog)
    selection = select_tasks(args.only_tasks, args.tasks) if args.only_tasks else args.tasks
    args.setting, args.instruction_type, args.host = "demo_clean", "unseen", "127.0.0.1"
    args.checkpoint_revision = ref.CHECKPOINT_REVISION if args.variant == "original" else "sha256:" + args.expected_sha
    identity = artifact_identity(args.variant, args.expected_sha)
    protocol = ref.run_protocol(args)
    protocol.update({
        "checkpoint": ref.CHECKPOINT if args.variant == "original" else args.variant,
        "base_checkpoint": ref.CHECKPOINT, "base_revision": ref.CHECKPOINT_REVISION,
        "base_sha256": SOURCE_SHA, "arm": identity, "split": args.split,
        "save_dev_observations": args.save_dev_observations,
        "evaluation_purpose": purpose(args.purpose, args.episodes),
        "selection": "full_official_suite" if all_official(args.tasks) else "subset",
        "official_catalog_size": len(catalog), "official_catalog_sha256": CATALOG_SHA,
        "bell_geometry_sampling": "World TCP, bell top, contacts immediately before each chunk and after each take_action. "
                                  "The official scorer checks every internal physics substep.",
    })
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if len(selection) > 1:
        # Keep one model server alive, but give each task its own SAPIEN process.
        # This lets a segfault or a driver abort leave the other tasks runnable.
        with ref.run_lock(args.output_dir):
            journal = ref.Journal(args, protocol)
            journal.summary()
            pending = [t for t in selection if len(journal.records[t]) < args.episodes]
        for task in pending:
            command = [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], "--only-tasks", task]
            for attempt in range(1, 3):
                rc = subprocess.run(command).returncode
                journal.event("task_process_exit", task=task, attempt=attempt, returncode=rc)
                if rc not in (-6, -9, -11, 134, 137, 139):
                    break
        with ref.run_lock(args.output_dir):
            journal = ref.Journal(args, protocol)
            complete = journal.summary()
            missing = [t for t in selection if len(journal.records[t]) < args.episodes]
            journal.event("selected_tasks_finished", planned_count=len(args.tasks), selected_count=len(selection),
                          selected_incomplete=missing, full_plan_complete=complete)
        return int(bool(missing))
    task = selection[0]
    with ref.run_lock(args.output_dir):
        journal = ref.Journal(args, protocol)
        journal.summary()
        if len(journal.records[task]) == args.episodes:
            return 0
        official, client_type = ref.load_evaluator(args)
        sys.modules[ref.POLICY_MODULE].eval = query_hook(ref, args.save_dev_observations)
        ref.TracedEnv = paired_env_class(ref)

        class CheckedClient(client_type):
            def __init__(self, **kwargs):
                super().__init__(**kwargs)
                try:
                    metadata = self.get_server_metadata()
                    for name, value in {**identity, "lingbot_commit": ref.LINGBOT_REVISION}.items():
                        if metadata.get(name) != value:
                            raise ValueError(f"Unexpected policy metadata for {name}: {metadata.get(name)}")
                    receipt = args.output_dir / "server-source.json"
                    if receipt.is_file():
                        previous = ref.read_json(receipt)
                        for key in ("policy_precision", *identity):
                            if previous[key] != metadata[key]:
                                raise ValueError(f"Server changed across resume: {key}")
                    else:
                        ref.atomic_json(receipt, metadata)
                    # Phase 1 journals the full receipt on policy_connected per
                    # attempt. A resumed run can change devices without losing
                    # the exact inference environment of already-scored episodes.
                except Exception:
                    self._ws.close()
                    raise

        journal.event("paired_run_started", variant=args.variant, split=args.split, task=task)
        try:
            ref.run_task(official, CheckedClient, journal, task)
        finally:
            complete = journal.summary()
            journal.event("paired_run_finished", task=task, complete=complete)
        return int(len(journal.records[task]) != args.episodes)


def read_json(path):
    return json.loads(path.read_text())


def paired_rows(root):
    protocol = read_json(root / "run.json")["protocol"]
    summary = read_json(root / "summary.json")
    tasks = protocol["tasks"]
    target = protocol["episodes_per_task"]
    errors = []
    if not tasks or len(set(tasks)) != len(tasks):
        raise ValueError(f"Invalid task list in {root}")
    if set(summary["tasks"]) != set(tasks):
        errors.append("summary_task_list")
    if protocol.get("selection") == "full_official_suite" and not all_official(tasks):
        errors.append("official_task_manifest")
    if "official_catalog_sha256" in protocol and protocol["official_catalog_sha256"] != CATALOG_SHA:
        errors.append("official_catalog_sha256")
    receipt_path = root / "server-source.json"
    first_server = read_json(receipt_path) if receipt_path.is_file() else {}
    attempts = {}
    stages = root / "stages.jsonl"
    if stages.is_file():
        with stages.open() as events:
            for line in events:
                if '"policy_connected"' in line:
                    event = json.loads(line)
                    if event["event"] == "policy_connected":
                        attempts[(event["task"], event["attempt_id"])] = event["metadata"]
    data = {t: {} for t in tasks}
    for path in sorted(root.glob("*/rollouts/*/episode.json")):
        task = path.parents[2].name
        if task not in data:
            errors.append(f"unexpected_task.{task}")
            continue
        episode = read_json(path)
        seed = episode["actual_seed"]
        rows = data[task]
        if episode["task"] != task or seed in rows or type(episode["official_success"]) is not bool:
            raise ValueError(f"Invalid or duplicate committed episode in {path}")
        if episode["episode_index"] != len(rows):
            errors.append(f"{task}.episode_index.{episode['episode_index']}")
        expected_seed = (max(rows) + 1) if rows else protocol["initial_candidate_seed"]
        if episode["requested_seed"] != expected_seed or seed < expected_seed:
            errors.append(f"{task}.{seed}.candidate_seed_sequence")
        if not 0 < episode["timesteps"] <= episode["step_limit"]:
            errors.append(f"{task}.{seed}.timesteps")
        queries = {}
        with (root / episode["trajectory"]).open() as stream:
            for line in stream:
                if '"paired_query"' not in line:
                    continue
                step = json.loads(line)
                if step["event"] == "paired_query":
                    index = step["chunk_index"]
                    if index in queries:
                        raise ValueError(f"Duplicate chunk {index} in {path}")
                    noise = step["noise"]
                    if (noise.get("seed") != derived_seed("flow", task, seed, index)
                            or noise.get("shape") != [1, 50, 75] or noise.get("dtype") != "torch.bfloat16"
                            or not re.fullmatch(r"[0-9a-f]{64}", str(noise.get("sha256")))):
                        errors.append(f"{task}.{seed}.noise_receipt_{index}")
                    if index == 0:
                        hashes = step.get("input_sha256", {})
                        expected_inputs = {"observation.state"} | {"observation.images." + cam for cam in CAMERAS}
                        if set(hashes) != expected_inputs or not all(
                            re.fullmatch(r"[0-9a-f]{64}", str(h)) for h in hashes.values()
                        ):
                            errors.append(f"{task}.{seed}.initial_input_receipts")
                    queries[index] = step
        if sorted(queries) != list(range(episode["policy_queries"])) or not queries:
            raise ValueError(f"Incomplete noise trace for {path}")
        server = attempts.get((task, episode["attempt_id"]))
        if not server:
            if protocol["arm"]["paired_runner_sha256"] != OLD_RUNNER_SHA:
                errors.append(f"{task}.{seed}.missing_attempt_receipt")
            server = first_server
        if any(server.get(key) != value for key, value in protocol["arm"].items()):
            errors.append(f"{task}.{seed}.checkpoint_receipt")
        rows[seed] = (episode, queries, server)
    total, successes = 0, 0
    for task, rows in data.items():
        scored, won = len(rows), sum(r[0]["official_success"] for r in rows.values())
        entry = summary["tasks"].get(task, {})
        if (entry.get("target"), entry.get("scored"), entry.get("successes")) != (target, scored, won):
            errors.append(f"{task}.summary_counts")
        total += scored
        successes += won
    if (summary["scored"], summary["successes"]) != (total, successes):
        errors.append("summary_totals")
    complete = all(len(r) == target for r in data.values())
    if summary["complete"] != complete:
        errors.append("summary_completion")
    return protocol, data, errors


OUTCOMES = {(False, False): "both_fail", (False, True): "repaired",
            (True, False): "regressed", (True, True): "both_succeed"}


def replay_core(arm):
    if arm.get("paired_runner_sha256") == OLD_RUNNER_SHA:
        return OLD_REPLAY_SHA
    return arm.get("replay_core_sha256", arm.get("paired_runner_sha256"))


def exact_mcnemar(counts):
    repairs, regressions = counts["repaired"], counts["regressed"]
    discordant = repairs + regressions
    tail = sum(math.comb(discordant, k) for k in range(min(repairs, regressions) + 1))
    return min(1.0, (2 * tail) / (1 << discordant))


def compare(args):
    p, base, original_errors = paired_rows(args.original)
    q, edited, edited_errors = paired_rows(args.edited)
    if p["arm"]["model_sha256"] != SOURCE_SHA or q["arm"]["model_sha256"] == SOURCE_SHA:
        raise ValueError("Supply the official original and a distinct edited model")
    errors = ["original." + e for e in original_errors] + ["edited." + e for e in edited_errors]
    tasks = list(dict.fromkeys([*p["tasks"], *q["tasks"]]))
    for key in ("run_seed", "split", "lingbot_git", "robotwin_git", "lingbot_file_sha256", "robotwin_file_sha256",
                "runner_sha256", "task_setting", "instruction_type", "official_instruction_pool_size",
                "policy_action_chunk_size", "episodes_per_task"):
        if p.get(key) != q.get(key):
            errors.append("protocol." + key)
    for key in ("config_sha256", "pair_protocol"):
        if p["arm"].get(key) != q["arm"].get(key):
            errors.append("protocol.arm." + key)
    if replay_core(p["arm"]) != replay_core(q["arm"]):
        errors.append("protocol.replay_core")
    if set(p["tasks"]) != set(q["tasks"]):
        errors.append("protocol.tasks")
    full_suite = all_official(p["tasks"]) and all_official(q["tasks"])
    if args.require_all and not full_suite:
        errors.append("official_50_required")
    n = p["episodes_per_task"]
    stage = p.get("evaluation_purpose", purpose("auto", n))
    if stage != q.get("evaluation_purpose", purpose("auto", q["episodes_per_task"])):
        errors.append("protocol.evaluation_purpose")
    protocol_ok = not errors
    per_task, all_scenes, all_counts = {}, [], Counter()
    uuid_differences = 0
    fully_paired = 0
    for task in tasks:
        left, right = base.get(task, {}), edited.get(task, {})
        before = sum(r[0]["official_success"] for r in left.values())
        after = sum(r[0]["official_success"] for r in right.values())
        local = []
        if len(left) != n or len(right) != q["episodes_per_task"]:
            local.append("incomplete_quota")
        if set(left) != set(right):
            local.append("accepted_scene_seeds")
        counts, scenes = Counter(), []
        for seed in sorted(set(left) & set(right)):
            (a, qa, sa), (b, qb, sb) = left[seed], right[seed]
            for key in ("instruction", "scene_parameters", "step_limit", "requested_seed", "episode_index"):
                if a.get(key) != b.get(key):
                    local.append(f"{seed}.{key}")
            for key in ("gpu_name", "torch", "cuda", "policy_precision", "lingbot_commit"):
                if not sa.get(key) or sa.get(key) != sb.get(key):
                    local.append(f"{seed}.server_{key}")
            if sa.get("gpu_uuid") != sb.get("gpu_uuid"):
                uuid_differences += 1
            if qa[0]["input_sha256"] != qb[0]["input_sha256"]:
                local.append(f"{seed}.first_observation")
            for i in range(min(len(qa), len(qb))):
                if qa[i]["noise"] != qb[i]["noise"]:
                    local.append(f"{seed}.flow_noise_chunk_{i}")
            ga, gb = qa[0].get("bell_geometry", {}), qb[0].get("bell_geometry", {})
            if ga and gb and ga["bell_top_world_m"] != gb["bell_top_world_m"]:
                local.append(f"{seed}.bell_top")
            old, new = a["official_success"], b["official_success"]
            label = OUTCOMES[old, new]
            counts[label] += 1
            scenes.append({"task": task, "seed": seed, "original": old, "edited": new,
                           "paired_outcome": label, "original_steps": a["timesteps"], "edited_steps": b["timesteps"]})
        comparable = protocol_ok and not local
        if comparable:
            fully_paired += 1
        else:
            errors.extend((task + "." if len(tasks) > 1 else "") + e for e in local)
        per_task[task] = {
            "target_per_arm": n, "paired_scene_count": len(scenes), "complete_and_matched": comparable,
            "mismatches": local, "original_successes": before, "original_total": len(left),
            "edited_successes": after, "edited_total": len(right),
            "original_success_rate": before / len(left) if left else None,
            "edited_success_rate": after / len(right) if right else None,
            "original_only_seeds": sorted(set(left) - set(right)),
            "edited_only_seeds": sorted(set(right) - set(left)),
            "delta_successes": after - before if comparable else None,
            "delta_percentage_points": 100 * (after - before) / n if comparable else None,
            "paired_counts": {k: counts[k] for k in OUTCOMES.values()},
            "exact_two_sided_mcnemar_p": exact_mcnemar(counts) if comparable else None,
        }
        all_counts.update(counts)
        all_scenes.extend(scenes)
    ok = not errors and fully_paired == len(tasks)
    orig_n = sum(len(x) for x in base.values())
    edit_n = sum(len(x) for x in edited.values())
    orig_won = sum(r["original_successes"] for r in per_task.values())
    edit_won = sum(r["edited_successes"] for r in per_task.values())
    micro = macro = None
    if ok:
        micro = {"original_rate": orig_won / orig_n, "edited_rate": edit_won / edit_n,
                 "delta_percentage_points": 100 * (edit_won / edit_n - orig_won / orig_n)}
        macro_old = sum(r["original_successes"] / r["original_total"] for r in per_task.values()) / len(tasks)
        macro_new = sum(r["edited_successes"] / r["edited_total"] for r in per_task.values()) / len(tasks)
        macro = {"original_rate": macro_old, "edited_rate": macro_new,
                 "delta_percentage_points": 100 * (macro_new - macro_old)}
    result = {
        "split": p["split"], "evaluation_purpose": stage, "episodes_per_task": n,
        "original_sha256": p["arm"]["model_sha256"], "edited_sha256": q["arm"]["model_sha256"],
        "matched_exactly": ok, "mismatches": errors, "paired_scene_count": len(all_scenes),
        "runner_files_identical": p["arm"]["paired_runner_sha256"] == q["arm"]["paired_runner_sha256"],
        "pairs_on_different_physical_gpu": uuid_differences,
        "coverage": {"official_task_count": 50, "original_planned_tasks": len(p["tasks"]),
                     "edited_planned_tasks": len(q["tasks"]), "completely_paired_tasks": fully_paired,
                     "official_50_complete_and_paired": full_suite and ok},
        "original_successes": orig_won, "original_total": orig_n, "edited_successes": edit_won, "edited_total": edit_n,
        "delta_successes": edit_won - orig_won if ok else None, "micro": micro, "macro": macro,
        "paired_counts": {k: all_counts[k] for k in OUTCOMES.values()},
        "exact_two_sided_mcnemar_p": exact_mcnemar(all_counts) if ok and len(tasks) == 1 else None,
        "per_task": per_task, "scenes": all_scenes,
    }
    print(json.dumps(result, indent=2))
    return int(not ok)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="command", required=True)
    s, e, c = (actions.add_parser(cmd) for cmd in ("serve", "eval", "compare"))
    catalog = actions.add_parser("catalog", help="Read the pinned official task names and step limits")
    catalog.add_argument("--robotwin-root", type=Path, required=True)
    for command in (s, e):
        command.add_argument("--variant", required=True)
        command.add_argument("--expected-sha", required=True)
        command.add_argument("--lingbot-root", type=Path, required=True)
        command.add_argument("--port", type=int, default=8023)
    s.add_argument("--checkpoint-dir", type=Path, required=True)
    e.add_argument("--robotwin-root", type=Path, required=True)
    e.add_argument("--phase1-runner", type=Path, required=True)
    e.add_argument("--output-dir", type=Path, required=True)
    e.add_argument("--split", choices=("dev", "holdout"), required=True)
    e.add_argument("--seed", type=int, required=True)
    e.add_argument("--episodes", type=int, default=10)
    e.add_argument("--tasks", dest="requested_tasks", default="click_bell",
                   help="Full planned task list, comma-separated, or all for the 50 official tasks")
    e.add_argument("--only-tasks", help="Run or retry these tasks within the full plan without changing its coverage")
    e.add_argument("--purpose", choices=("auto", "screening", "pilot", "validation"), default="auto",
                   help="Declared use of the results. One or two scenes per task are always labelled screening.")
    e.add_argument("--save-dev-observations", action="store_true")
    e.add_argument("--attempts", type=int, default=3)
    e.add_argument("--connect-timeout", type=int, default=120)
    e.add_argument("--inference-timeout", type=int, default=180)
    c.add_argument("original", type=Path)
    c.add_argument("edited", type=Path)
    c.add_argument("--require-all", action="store_true", help="Require all 50 official tasks in both arms")
    args = parser.parse_args()
    if args.command == "catalog":
        tasks = task_catalog(args.robotwin_root)
        print(json.dumps({"source": CATALOG_PATH, "sha256": CATALOG_SHA, "count": len(tasks), "step_limits": tasks},
                         indent=2))
        return 0
    if args.command in ("serve", "eval"):
        if not re.fullmatch("[0-9a-f]{64}", args.expected_sha) or (args.variant == "original" and args.expected_sha != SOURCE_SHA):
            parser.error("Supply the full lowercase SHA-256 of the chosen checkpoint")
        if not 1 <= args.port <= 65535:
            parser.error("Invalid policy port")
    if args.command == "eval":
        if not 1 <= args.episodes <= 100 or not 0 <= args.seed <= 42948:
            parser.error("Use 1–100 episodes and a valid RoboTwin run seed")
        if args.split == "holdout" and (args.save_dev_observations or args.seed < 2):
            parser.error("The holdout uses a fresh seed range (>= 2) and excludes dev observation dumps")
        if args.split == "dev" and args.seed >= 2:
            parser.error("Development uses previously observed run seeds 0 or 1")
    return {"serve": serve, "eval": evaluate, "compare": compare}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
