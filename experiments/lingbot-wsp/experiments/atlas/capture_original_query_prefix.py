#!/usr/bin/env python3
"""Replay the official prefix of known development scenes to capture a late query."""

from contextlib import nullcontext
import hashlib
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import audit_capture as audit
import run_alarmclock_edit_trial as trial
from precheck_scene import ObservationCaptured
from summarize import read_object, require, write_report


SCHEMA = "wsp-original-development-query-prefix-v1"


def capture_case(runtime, selected, root, port, reference):
    run = Path(selected["source_run"]).resolve(strict=True)
    task, seed, chunk = (selected[k] for k in ("task", "seed", "chunk"))
    source_path, episode = audit.episodes(run, task)[seed]
    original_queries, original_actions = audit.timeline(source_path)
    query = original_queries[chunk]
    source = read_object(run / "run.json")["protocol"]
    require(source["arm"]["variant"] == "original" and source["arm"]["model_sha256"] == trial.paired.SOURCE_SHA
            and query["timestep"] == 50 * chunk, "Invalid original replay provenance")
    same_device = selected["match_archived_input"]
    historical_text = selected.get("replay_archived_instruction", False)
    require(type(historical_text) is bool, "replay_archived_instruction must be boolean")
    expected_success = selected.get("require_scored_outcome")
    if expected_success is None and selected.get("require_scored_success", False):
        expected_success = True
    require(expected_success is None or type(expected_success) is bool, "The expected rollout outcome must be boolean")
    score_capture = expected_success is not None
    execute_prefix = selected.get("execute_query_prefix", 0)
    require(type(execute_prefix) is int and 0 <= execute_prefix <= audit.replay.ACTION_STEPS
            and not (execute_prefix and score_capture), "Choose a bounded query action prefix or an official score")
    prior = selected.get("capture_prior_queries", [])
    require(isinstance(prior,list) and all(type(k) is int and 0 <= k < chunk for k in prior)
            and len(prior) == len(set(prior)) and (not prior or same_device),
            "Earlier packets require distinct pre-target queries on the archived device")
    first_action = query["timestep"]
    server_info = read_object(run / "server-source.json")
    identity = trial.paired.artifact_identity("original", trial.paired.SOURCE_SHA)
    server = {**identity, "lingbot_commit": reference.LINGBOT_REVISION, "policy_precision": "bfloat16"}
    if same_device:
        server["gpu_uuid"] = server_info["gpu_uuid"]
    cli = SimpleNamespace(lingbot_root=runtime / "lingbot-vla", robotwin_root=runtime / "RoboTwin", tasks=[task],
                          seed=episode["run_seed"], episodes=100, setting=episode["setting"],
                          instruction_type=episode["instruction_type"], checkpoint_revision=reference.CHECKPOINT_REVISION,
                          port=port, host="127.0.0.1", connect_timeout=120, inference_timeout=180,
                          output_dir=root / "prefix")
    live = reference.run_protocol(cli)
    for field in ("lingbot_file_sha256", "robotwin_file_sha256", "task_setting", "instruction_type", "run_seed"):
        require(source[field] == live[field], f"Official replay protocol differs at {field}")
    cli.output_dir.mkdir(parents=True)
    journal = reference.Journal(cli, {**live, "arm": identity, "initial_candidate_seed": seed,
                                      "evaluation_purpose": "observe_original_query_prefix"})
    setup_index = episode["episode_index"]
    source_gate_path = source_path.parent / "first-query-gate.json"
    if source_gate_path.is_file():
        source_gate = read_object(source_gate_path)
        require(source_gate["actual_seed"] == seed and source_gate["first_chunk_flow_seed"] == original_queries[0]["noise"]["seed"],
                "The source rollout's scene-setup receipt does not identify this query")
        setup_index = source_gate["setup_episode_index"]
    gate = {"schema": SCHEMA, "task": task, "actual_seed": seed, "setup_episode_index": setup_index,
            "initial_input_sha256": original_queries[0]["input_sha256"] if same_device else None,
            "first_chunk_flow_seed": original_queries[0]["noise"]["seed"],
            "instruction_sha256": hashlib.sha256(episode["instruction"].encode()).hexdigest(),
            "variant": "original", "model_sha256": trial.paired.SOURCE_SHA}
    parent = trial.locked.GuardedConnection if same_device else trial.OriginalInputCapture
    matched = []
    captured = None
    prior_captures = []
    executed, physics = [], {}
    source_sha = trial.paired.hash_file(source_path)
    factory = trial.locked.locked_env_class

    def replay_environment(reference, expected):
        base = factory(reference, expected)

        class ArchivedInstructionEnv(base):
            def set_instruction(self, instruction):
                if not (same_device or historical_text):
                    return super().set_instruction(instruction)
                require(self.seed == seed and self.expert_info == episode["scene_parameters"],
                        "The archived instruction must be replayed in its original scene")
                if instruction != episode["instruction"]:
                    self.event("replayed_original_instruction", source_episode_sha256=source_sha,
                               generated_instruction_sha256=hashlib.sha256(instruction.encode()).hexdigest(),
                               replayed_instruction_sha256=gate["instruction_sha256"])
                return super().set_instruction(episode["instruction"])

            def write_physics(self, row):
                super().write_physics(row)
                if execute_prefix and row["event"] == "executed_action":
                    step = row["timestep"]
                    if first_action - 1 <= step < first_action + execute_prefix:
                        physics[step] = row["state"]

            def log_step(self, record):
                super().log_step(record)
                if not execute_prefix or captured is None or record["event"] != "executed_action":
                    return
                step = record["timestep"]
                require(step == first_action + len(executed) and record["chunk_index"] == chunk
                        and step in physics and physics[step]["action_index"] == step and not physics[step].get("missing"),
                        "The actual queried action or its physics sample is incomplete")
                executed.append({"trace": record, "physics": physics[step]})
                if len(executed) == execute_prefix:
                    self.timeline.flush()
                    before = physics.get(first_action - 1)
                    require(first_action == 0 or (before is not None and not before.get("missing")),
                            "The actual query input-time physics sample is incomplete")
                    captured["executed_query_prefix"] = {"before": before, "actions": executed}
                    raise ObservationCaptured()

        return ArchivedInstructionEnv

    class Capture(parent):
        def verify_first_query(self, request):
            if not same_device and not historical_text:
                # This is a fresh diagnostic replay of the same randomized seed.
                # Preserve the exact official instruction generated on this runtime.
                self.expected["instruction_sha256"] = hashlib.sha256(request["task"].encode()).hexdigest()
            super().verify_first_query(request)

        def infer(self, request):
            nonlocal captured
            k = self.env.chunk_index
            if score_capture and k > chunk:
                return super().infer(request)
            require(k <= chunk and self.env.take_action_cnt == 50 * k
                    and self.env.expert_info == episode["scene_parameters"], "Replay scene or query index differs")
            digests = trial.locked.input_digests(request)
            reply = super().infer(request)
            actions = np.asarray(reply["action"], dtype=np.float32)
            require(actions.shape == (50, 14) and np.isfinite(actions).all(), "Invalid original policy reply")
            if same_device:
                expected = original_queries[k]
                issued = [original_actions[t] for t in range(50 * k, min(50 * (k+1), episode["timesteps"]))]
                require(digests == expected["input_sha256"] and reply["wsp_noise"] == expected["noise"]
                        and audit.matches_commands(issued, actions), f"Archived original trajectory differs at Q{k}")
                matched.append(k)
            if k < chunk and k not in prior:
                return reply
            wire = root / f"chunk_{k:03d}.npz"
            with wire.open("xb") as output:
                np.savez_compressed(output, **{cam: request["observation.images." + cam] for cam in trial.paired.CAMERAS},
                                    state=request["observation.state"], task=np.array(request["task"]), action=actions,
                                    actual_seed=seed, chunk_index=k, noise_seed=reply["wsp_noise"]["seed"])
            receipt = {"schema": SCHEMA, "role": selected["role"],
                        "episode": {**episode, "instruction": request["task"]},
                        "source_episode_sha256": source_sha,
                        "query": {"chunk_index": k, "timestep": self.env.take_action_cnt, "noise": reply["wsp_noise"],
                                  "input_sha256": digests},
                        "matching_archived_queries": list(matched), "original_server": self.checked_metadata(),
                        "packet": wire.name, "packet_sha256": trial.paired.hash_file(wire),
                        "scored_on_capture_runtime": False}
            if k < chunk:
                prior_captures.append(receipt)
                return reply
            captured = receipt
            if prior:
                require([r["query"]["chunk_index"] for r in prior_captures] == sorted(prior),
                        "One or more requested earlier packets were not captured")
                captured["prior_query_captures"] = prior_captures
            if score_capture or execute_prefix:
                return reply
            raise ObservationCaptured()

    evaluator, client = reference.load_evaluator(cli)
    environment = patch.object(trial.locked, "locked_env_class", replay_environment) if same_device or historical_text or execute_prefix else nullcontext()
    with environment, patch.object(trial.locked, "GuardedConnection", Capture):
        try:
            trial.locked.evaluate_one(reference, evaluator, client, cli, journal, gate, server)
        except ObservationCaptured:
            require(captured is not None and not journal.records[task], "Prefix capture produced a score or no packet")
            require(not execute_prefix or len(executed) == execute_prefix, "Missing actual query-prefix actions")
            write_report(captured, root / "receipt.json")
            return captured
    if score_capture:
        finished, = journal.records[task]
        require(captured is not None and finished["official_success"] is expected_success,
                f"The same-device original did not reach Q{chunk} with the expected official outcome")
        captured["episode"] = finished
        captured["scored_on_capture_runtime"] = True
        write_report(captured, root / "receipt.json")
        return captured
    if execute_prefix and captured is not None:
        raise ValueError(f"Original episode executed only {len(executed)} of the requested {execute_prefix} Q{chunk} actions")
    raise ValueError(f"Original episode finished before the requested Q{chunk}")


def collect(runtime, plan, output, port):
    sources = read_object(plan)["cases"]
    require(sources and len({(c["task"], c["seed"], c["chunk"]) for c in sources}) == len(sources),
            "Choose distinct original source queries")
    reference = trial.paired.load_phase1(trial.locked.WSP / "phase1/phase1_eval.py")
    tasks = trial.paired.task_catalog(runtime / "RoboTwin")
    cwd = Path.cwd()
    results = []
    for case in sources:
        seed, chunk, task = (case[k] for k in ("seed", "chunk", "task"))
        require(task in tasks and type(seed) is int and type(chunk) is int and chunk >= 0,
                "Invalid original phase selection")
        folder = output / f"{task}_{seed}_q{chunk}"
        try:
            packet = capture_case(runtime, case, folder, port, reference)
            result = {"seed": seed, "chunk": chunk, "task": task, "role": case["role"], "status": "captured",
                      "receipt": str((folder / "receipt.json").relative_to(output)),
                      "matching_archived_queries": packet["matching_archived_queries"]}
        except Exception as error:
            result = {"seed": seed, "chunk": chunk, "task": task, "role": case["role"], "status": "capture_error",
                      "error": f"{type(error).__name__}: {error}"}
        finally:
            os.chdir(cwd)
        results.append(result)
        write_report({"schema": SCHEMA, "scope": "development observations", "records": results}, output / "capture_summary.json")
        print(result, flush=True)
    return int(any(row["status"] != "captured" for row in results))


def read_prefix_recordings(folder):
    """Load the separately stored native requests with their original-policy receipts."""
    ledger = read_object(folder / "capture_summary.json")
    require(ledger["schema"] == SCHEMA, "Expected an original query-prefix capture")
    records, roles, device_ids = {}, {}, set()
    for row in ledger["records"]:
        if row["status"] != "captured":
            continue
        receipt_path = (folder / row["receipt"]).resolve(strict=True)
        require(receipt_path.is_relative_to(folder.resolve()), "Query receipt lies outside its collection")
        receipt = read_object(receipt_path)
        episode, query, server = (receipt[k] for k in ("episode", "query", "original_server"))
        path = (receipt_path.parent / receipt["packet"]).resolve(strict=True)
        key = episode["task"], episode["actual_seed"], query["chunk_index"]
        require(receipt["schema"] == SCHEMA and key == (row["task"], row["seed"], row["chunk"])
                and query["timestep"] == 50 * key[2] and key not in records
                and server["variant"] == "original" and server["model_sha256"] == trial.paired.SOURCE_SHA
                and server["gpu_uuid"] and path.parent == receipt_path.parent
                and trial.paired.hash_file(path) == receipt["packet_sha256"], "Invalid original query-prefix receipt")
        record = audit.replay.Recording(path, episode, query)
        audit.replay.load_observation(record, np)
        records[key] = record
        roles[key] = receipt["role"]
        device_ids.add(server["gpu_uuid"])
    require(records and len(device_ids) == 1, "Capture requires native records from one accelerator")
    return records, roles, next(iter(device_ids))


def read_guarded_development_inputs(selection):
    """Combine native late inputs and previously verified original Development trials."""
    from collect_alarmclock_paired_original import read_references

    plan = read_object(selection)
    late, roles, gpu = read_prefix_recordings(Path(plan["prefix_capture"]))
    for path in plan.get("extra_prefix_captures", []):
        extra, extra_roles, extra_gpu = read_prefix_recordings(Path(path))
        require(gpu == extra_gpu and not late.keys() & extra.keys(),
                "Late protection observations require the same GPU and distinct query identities")
        late.update(extra)
        roles.update(extra_roles)
    historical = Path(plan["historical_development"])
    evidence = []
    available = dict(late)
    bell_panel = plan.get("frozen_bell_original_panel")
    if bell_panel:
        import run_bell_frozen_followup_trial as bell_panel_reader

        root = Path(bell_panel)
        cases, panel_gpu, panel_sha = bell_panel_reader.sources(root)
        require(panel_gpu == gpu, "The scored Bell originals must use the query capture GPU")
        task = bell_panel_reader.TASK
        paths = audit.episodes(root / "original" / task, task)
        for item in plan["queries"]:
            key = item["task"], item["seed"], item["chunk"]
            name, seed, chunk = key
            if name != task or seed not in cases or chunk not in (0, 1):
                continue
            episode, queries, _, _, _, _ = cases[seed]
            require(chunk in queries and key not in available, f"Missing or repeated scored Bell query {key}")
            path = paths[seed][0].parent / f"observations/chunk_{chunk:03d}.npz"
            available[key] = audit.replay.Recording(path, episode, queries[chunk])
        evidence.append({"task": task, "sha256": panel_sha, "gpu_uuid": panel_gpu})
    for group in plan["original_panels"]:
        roster, digest = trial.load_panel(Path(group["panel_file"]) if group.get("panel_file") else None)
        protocol, archived = trial.sources(historical, roster, digest)
        _, _, report, observations = read_references(Path(group["root"]), protocol, archived, roster, digest)
        require(report["gpu_uuid"] == gpu and not available.keys() & observations.keys(),
                "The control observations require the same GPU and distinct query identities")
        evidence.append(report)
        available.update(observations)
    selected = {}
    for item in plan["queries"]:
        key = item["task"], item["seed"], item["chunk"]
        require(key in available and key not in selected, f"Missing or repeated original query {key}")
        if key in roles:
            require(roles[key] == item.get("capture_role", item["role"]), f"Late capture role differs for {key}")
        selected[key] = available[key]
    return {"schema": "wsp-late-query-development-replay-v1", "scope": "development capture",
            "purpose": "Probe original model late-phase trigger and protections", "gpu_uuid": gpu,
            "original_panels": evidence, "queries": plan["queries"]}, selected
