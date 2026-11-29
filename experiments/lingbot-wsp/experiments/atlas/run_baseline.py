#!/usr/bin/env python3
"""Resume one task of the official LingBot randomized baseline with passive telemetry."""

import argparse
import contextlib
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np


WSP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WSP / "phase2"))
import paired_eval as paired
from telemetry import Telemetry
from prepare_randomized import CENTRAL_SHA, EXPECTED, MANIFEST_SHA, REVISION as RANDOMIZED_ASSET_REVISION


TARGET_EPISODES = 100
ATLAS_RUN_SEED = 31
RUN_SCHEMA = "lingbot-failure-atlas-run-v1"
EPISODE_SCHEMA = "lingbot-failure-atlas-episode-v1"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("lingbot-root", "robotwin-root", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--texture-receipt", type=Path)
    parser.add_argument("--port", type=int, default=8040)
    parser.add_argument("--max-new", type=int, default=TARGET_EPISODES,
                        help="Maximum new episodes during this invocation of the 100-episode task")
    parser.add_argument("--attempts", type=int, default=2)
    args = parser.parse_args()
    if not (1 <= args.max_new <= TARGET_EPISODES and 1 <= args.port <= 65535 and args.attempts > 0):
        parser.error("Invalid invocation limit, port or retry count")
    for name in ("lingbot_root", "robotwin_root", "output_dir"):
        setattr(args, name, getattr(args, name).resolve())
    if args.texture_receipt is None:
        args.texture_receipt = args.robotwin_root.parent / "failure_atlas/official_randomized_textures.json"
    args.texture_receipt = args.texture_receipt.resolve()
    args.setting = "demo_randomized"
    args.instruction_type = "unseen"
    args.host = "127.0.0.1"
    args.episodes = TARGET_EPISODES
    args.seed = ATLAS_RUN_SEED
    args.tasks = [args.task]
    args.connect_timeout = 120
    args.inference_timeout = 180
    return args


def atlas_env_class(ref):
    paired_env = paired.paired_env_class(ref)

    class AtlasEnv(paired_env):
        def start_rollout(self):
            super().start_rollout()
            self.telemetry = None
            self.physics = None
            self.initial_telemetry = {}
            self.realized_randomization = {}
            self.physics_errors = []
            self.physics_steps = 0
            self.first_frame = None
            self.latest_frame = None
            self.latest_frame_timestep = None
            self.first_query = None
            self.expert_elapsed_s = round(self.started_at - self.candidate_started_at, 6)

        def note_physics_error(self, sample, error):
            self.physics_errors.append({"timestep": sample, "type": type(error).__name__, "detail": str(error)[:300]})

        def write_physics(self, row):
            self.physics.write(json.dumps(row, default=ref.json_default, ensure_ascii=False, allow_nan=False) + "\n")

        def set_instruction(self, instruction):
            super().set_instruction(instruction)
            self.physics = gzip.open(self.directory / "physics.jsonl.gz.part", "wt", encoding="utf-8", compresslevel=3)
            try:
                info = getattr(self.env, "info", {})
                self.realized_randomization = {
                    "table_z_bias": getattr(self.env, "table_z_bias", None),
                    "crazy_random_light": getattr(self.env, "crazy_random_light", None),
                    "cluttered_table_info": info.get("cluttered_table_info"),
                    "texture_info": info.get("texture_info"),
                }
            except Exception as error:
                self.note_physics_error(None, error)
            try:
                self.telemetry = Telemetry(self.env)
                self.initial_telemetry = self.telemetry.initial()
                self.write_physics({"event": "initial", "state": self.initial_telemetry,
                                    "realized_randomization": self.realized_randomization})
            except Exception as error:
                self.note_physics_error(None, error)
                self.write_physics({"event": "initial_error", **self.physics_errors[-1]})

        def keep_camera_frame(self, observation):
            frame = np.asarray(observation["observation"]["head_camera"]["rgb"]).copy()
            if self.first_frame is None:
                self.first_frame = frame
            self.latest_frame = frame
            self.latest_frame_timestep = self.take_action_cnt

        def log_step(self, record):
            if record["event"] == "paired_query" and self.first_query is None:
                self.first_query = {key: record[key] for key in ("input_sha256", "noise")}
            if record["event"] == "executed_action" and self.telemetry is not None and self.physics is not None:
                timestep = record["timestep"]
                try:
                    self.write_physics({"event": "executed_action", "timestep": timestep,
                                        "state": self.telemetry.observe()})
                    self.physics_steps += 1
                except Exception as error:
                    self.note_physics_error(timestep, error)
                    self.write_physics({"event": "sample_error", **self.physics_errors[-1]})
            super().log_step(record)

        def commit_rollout(self):
            success = bool(self.env.eval_success)
            self.physics.close()
            self.physics = None
            trace_path = self.directory / "physics.jsonl.gz"
            (self.directory / "physics.jsonl.gz.part").replace(trace_path)
            frames_path = self.directory / "keyframes.npz"
            with frames_path.open("wb") as output:
                np.savez_compressed(output, head_first=self.first_frame, head_last_policy_query=self.latest_frame,
                                    last_policy_query_timestep=self.latest_frame_timestep)
            diagnostic = {}
            if self.telemetry is not None:
                try:
                    diagnostic = self.telemetry.summary(success)
                except Exception as error:
                    self.note_physics_error(None, error)
                finally:
                    self.telemetry = None
            termination = "official_success" if success else "official_step_limit"
            if not success and self.action_count < int(self.step_lim):
                termination = "official_other_termination"
            complete_samples = diagnostic.get("complete_action_samples") == self.action_count
            status = ("complete" if self.physics_steps == self.action_count and complete_samples
                      and not self.physics_errors else "partial")
            ref.atomic_json(self.directory / "atlas.json", {
                "schema": EPISODE_SCHEMA,
                **self.context(),
                "termination_reason": termination,
                "failure_stage": diagnostic.get("failure_stage", "unclassified" if not success else "not_applicable"),
                "failure_mode": diagnostic.get("failure_mode", "unclassified" if not success else "not_applicable"),
                "evidence": diagnostic.get("evidence", []),
                "telemetry": {"status": status, "recorded_steps": self.physics_steps,
                              "failed_samples": len(self.physics_errors), "errors": self.physics_errors,
                              "initial": self.initial_telemetry, "summary": diagnostic,
                              "artifact": trace_path.name, "sha256": paired.hash_file(trace_path)},
                "realized_randomization": self.realized_randomization,
                "first_policy_query": self.first_query,
                "instruction_sha256": hashlib.sha256(self.prompt.encode()).hexdigest(),
                "keyframes": {"artifact": frames_path.name, "sampled_policy_queries": [0, self.latest_frame_timestep]},
                "expert_elapsed_s": self.expert_elapsed_s,
                "official_success": success,
            })
            super().commit_rollout()

        def cleanup(self):
            self.telemetry = None
            if getattr(self, "physics", None) is not None:
                with contextlib.suppress(Exception):
                    self.physics.close()
            super().cleanup()

    return AtlasEnv


def run_baseline(args):
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("The official RoboTwin video path requires ffmpeg")
    task_catalog = paired.task_catalog(args.robotwin_root)
    if args.task not in task_catalog:
        raise ValueError(f"Task is outside the pinned official catalog: {args.task}")
    textures = json.loads(args.texture_receipt.read_text())
    texture_directory = args.robotwin_root / "assets/background_texture/unseen"
    if (textures["revision"] != RANDOMIZED_ASSET_REVISION or textures["central_sha256"] != CENTRAL_SHA
            or textures["manifest_sha256"] != MANIFEST_SHA or set(textures["files"]) != EXPECTED
            or {path.name for path in texture_directory.iterdir()} != EXPECTED):
        raise ValueError("The evaluated RoboTwin unseen texture split differs from its official receipt")
    if any((texture_directory / name).stat().st_size != meta["bytes"] for name, meta in textures["files"].items()):
        raise ValueError("Invalid evaluated RoboTwin texture file size")
    ref = paired.load_phase1(WSP / "phase1/phase1_eval.py")
    args.checkpoint_revision = ref.CHECKPOINT_REVISION
    protocol = ref.run_protocol(args)
    identity = paired.artifact_identity("original", paired.SOURCE_SHA)
    protocol.update({
        "atlas_schema": RUN_SCHEMA,
        "atlas_purpose": "baseline",
        "evaluation_purpose": "baseline_atlas",
        "base_sha256": paired.SOURCE_SHA,
        "arm": identity,
        "official_catalog_sha256": paired.CATALOG_SHA,
        "randomized_asset_revision": RANDOMIZED_ASSET_REVISION,
        "randomized_texture_manifest_sha256": MANIFEST_SHA,
        "atlas_runner_sha256": paired.hash_file(Path(__file__)),
        "telemetry_sha256": paired.hash_file(Path(__file__).with_name("telemetry.py")),
        "physics_sampling": "After each applied control action. Contact samples do not advance physics or render.",
        "randomization_protocol": "Official demo_randomized and unseen instructions. Atlas held-out sets use other seed namespaces.",
    })
    args.output_dir.mkdir(parents=True, exist_ok=True)

    class AtlasJournal(ref.Journal):
        def summary(self):
            invocation_target = self.cli.episodes
            self.cli.episodes = TARGET_EPISODES
            try:
                return super().summary()
            finally:
                self.cli.episodes = invocation_target

        def event(self, name, **fields):
            if name == "task_completed" and self.cli.episodes < TARGET_EPISODES:
                name = "invocation_quota_reached"
            super().event(name, **fields)

    with ref.run_lock(args.output_dir):
        journal = AtlasJournal(args, protocol)
        if journal.summary():
            return 0
        existing = len(journal.records[args.task])
        args.episodes = min(TARGET_EPISODES, existing + args.max_new)
        evaluator, client_type = ref.load_evaluator(args)
        ref.TracedEnv = atlas_env_class(ref)
        original_query = paired.query_hook(ref, False)

        def traced_query(env, connection, observation):
            env.keep_camera_frame(observation)
            return original_query(env, connection, observation)

        sys.modules[ref.POLICY_MODULE].eval = traced_query

        class CheckedClient(client_type):
            def __init__(self, **kwargs):
                super().__init__(**kwargs)
                try:
                    metadata = self.get_server_metadata()
                    expected = {**identity, "lingbot_commit": ref.LINGBOT_REVISION, "policy_precision": "bfloat16"}
                    for key, value in expected.items():
                        if metadata.get(key) != value:
                            raise ValueError(f"Official baseline server differs at {key}")
                    receipt = args.output_dir / "server-source.json"
                    if receipt.is_file():
                        previous = ref.read_json(receipt)
                        if any(previous.get(key) != value for key, value in expected.items()):
                            raise ValueError("The original server receipt changed across invocations")
                    else:
                        ref.atomic_json(receipt, metadata)
                except Exception:
                    self._ws.close()
                    raise

        journal.event("atlas_invocation_started", task=args.task, existing=existing, stop_at=args.episodes)
        try:
            ref.run_task(evaluator, CheckedClient, journal, args.task)
        finally:
            journal.summary()
        return int(len(journal.records[args.task]) != args.episodes)


if __name__ == "__main__":
    raise SystemExit(run_baseline(parse_args()))
