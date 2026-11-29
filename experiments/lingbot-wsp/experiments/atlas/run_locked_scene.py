#!/usr/bin/env python3
"""Evaluate one sealed RoboTwin scene on one frozen model arm.

Run from the independent evaluator's private process in the pinned simulator.
Supply the original precheck receipt and the externally recorded candidate lock
SHA-256. Start the verified Phase 2 policy server for the arm on localhost. The
locked seed is tried exactly once, including the official expert check and
second setup. A guard compares the first policy packet before any observation
is sent. Official scoring, per-step traces and video use the existing runner.

Use one serialized invocation per scene and arm. Completed runs are reused
when invoked again. After all arms finish, give split_manifest.py verify the
private output subtree <output-root>/<study-id>/<split>. All seed receipts,
simulator logs and results stay with the independent evaluator. A shared user
account offers procedural custody with owner-only file modes.
"""

import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import sys
import traceback
import uuid

from precheck_scene import WSP, input_digests, paired, source_protocol
from split_manifest import (SCENE, candidate_lock_path, condition_from_run, integer, normalize_scene,
                            read_candidate_lock, read_locked, window)
from summarize import INPUT_HASH_KEYS, digest_json, is_sha256, read_object, require


SCHEMA = "wsp-phase3-locked-scene-run-v1"
GATE_SCHEMA = "wsp-phase3-first-policy-request-v1"


class LockedSceneMismatch(BaseException):
    """Abort before official expert screening can advance to an unlocked seed."""


def load_assignment(cli, tasks):
    private, published = read_locked(cli.private, cli.public)
    candidates = read_candidate_lock(candidate_lock_path(cli.private), published)
    require(digest_json(candidates) == cli.expect_candidate_lock, "frozen model arms differ from the recorded lock digest")
    require(cli.arm in candidates["arms"], "requested arm was not frozen")
    raw = cli.scene_receipt.read_bytes()
    receipt_sha = hashlib.sha256(raw).hexdigest()
    receipt = json.loads(raw)
    require(receipt.get("schema") == SCENE and receipt.get("expert_accepted") is True
            and integer(receipt.get("policy_calls"), 0, 0) and integer(receipt.get("policy_actions"), 0, 0)
            and integer(receipt.get("offline_reset_hook_calls"), 1, 1), "expected an unqueried official precheck receipt")
    scene = normalize_scene(receipt, tasks)
    locked = private["splits"][cli.split]["scenes"]
    require(locked.count({**scene, "expert_receipt_sha256": receipt_sha}) == 1,
            "the exact receipt is absent from the selected locked split")
    preflight = receipt["protocol"]
    require(digest_json(preflight) == receipt.get("protocol_sha256") and condition_from_run(preflight) == scene["condition"],
            "precheck protocol or condition does not match the frozen scene")
    index = preflight.get("setup_episode_index")
    require(integer(index, 0, 99), "invalid locked scene setup index")
    hashes = receipt["initial_input_sha256"]
    require(isinstance(hashes, dict) and set(hashes) == INPUT_HASH_KEYS and all(is_sha256(x) for x in hashes.values())
            and hashes["observation.images.cam_high"] == scene["fingerprints"]["initial_head_rgb_sha256"]
            and digest_json(hashes) == scene["fingerprints"].get("initial_observation_sha256"),
            "precheck initial input digests do not match the frozen scene fingerprints")
    require(is_sha256(receipt.get("instruction_sha256")), "precheck instruction digest is missing")
    seed = scene["actual_seed"]
    expected_noise = paired.derived_seed("flow", scene["task"], seed, 0)
    require(integer(receipt.get("first_chunk_flow_seed"), expected_noise, expected_noise),
            "precheck flow seed disagrees with the paired release protocol")
    expected = {"schema": GATE_SCHEMA, "task": scene["task"], "actual_seed": seed, "setup_episode_index": index,
                "initial_input_sha256": hashes, "instruction_sha256": receipt["instruction_sha256"],
                "first_chunk_flow_seed": expected_noise, "expert_receipt_sha256": receipt_sha,
                "candidate_lock_sha256": cli.expect_candidate_lock, "variant": cli.arm,
                "model_sha256": candidates["arms"][cli.arm]}
    return published, receipt, scene, expected


def locked_env_class(reference, expected):
    from run_baseline import atlas_env_class

    class LockedEnv(atlas_env_class(reference)):
        setup_calls = 0

        def setup_demo(self, now_ep_num, seed, **config):
            if self.completed:
                raise reference.QuotaReached()
            if now_ep_num != 0 or self.setup_calls >= 2 or seed != expected["actual_seed"]:
                raise LockedSceneMismatch("official evaluation attempted an unlocked setup")
            result = super().setup_demo(now_ep_num, seed, **config)
            self.setup_calls += 1
            return result

    return LockedEnv


class GuardedConnection:
    def __init__(self, raw, env, expected, server_expected, reference):
        self.raw = raw
        self.env = env
        self.expected = expected
        self.server_expected = server_expected
        self.reference = reference
        self.reset_calls = 0
        self.first_query_checked = False

    def checked_metadata(self):
        metadata = self.raw.get_server_metadata()
        require(all(metadata.get(key) == value for key, value in self.server_expected.items()),
                "policy server identity does not match the frozen arm")
        return metadata

    def reset(self, embodiment):
        require(embodiment == "aloha-agilex" and self.reset_calls == 0, "unexpected locked-scene policy reset")
        self.checked_metadata()
        self.raw.reset(embodiment)
        self.reset_calls += 1

    def verify_first_query(self, request):
        env = self.env
        expected = self.expected
        self.checked_metadata()
        require(self.reset_calls == 1 and env.setup_calls == 2 and env.seed == expected["actual_seed"]
                and env.ep_num == expected["setup_episode_index"] and env.chunk_index == 0 and env.take_action_cnt == 0,
                "first policy request does not follow the locked accepted scene setup")
        require(input_digests(request) == expected["initial_input_sha256"],
                "initial camera or joint observation differs from the precheck")
        instruction = request["task"]
        require(isinstance(instruction, str) and instruction == env.prompt
                and hashlib.sha256(instruction.encode()).hexdigest() == expected["instruction_sha256"],
                "official instruction differs from the precheck")
        require(integer(request["wsp_noise_seed"], expected["first_chunk_flow_seed"], expected["first_chunk_flow_seed"]),
                "initial policy flow seed differs from the precheck")
        self.reference.atomic_json(env.directory / "first-query-gate.json", expected)
        self.first_query_checked = True

    def infer(self, request):
        if not self.first_query_checked:
            self.verify_first_query(request)
        response = self.raw.infer(request)
        noise = response.get("wsp_noise", {})
        seed = request["wsp_noise_seed"]
        require(integer(noise.get("seed"), seed, seed) and is_sha256(noise.get("sha256"))
                and noise.get("shape") == [1, 50, 75] and noise.get("dtype") == "torch.bfloat16",
                "policy reply lacks matching BF16 flow-noise evidence")
        return response


def audit_commit(reference, journal, expected, server_expected):
    record, = journal.records[expected["task"]]
    require(type(record["official_success"]) is bool and record["actual_seed"] == expected["actual_seed"]
            and record["initial_head_rgb_sha256"] == expected["initial_input_sha256"]["observation.images.cam_high"],
            "committed episode does not match the locked precheck")
    directory = (journal.root / record["trajectory"]).parent
    require(read_object(directory / "first-query-gate.json") == expected, "committed episode lacks its first-query gate")
    atlas = read_object(directory / "atlas.json")
    require(atlas["first_policy_query"]["input_sha256"] == expected["initial_input_sha256"]
            and atlas["instruction_sha256"] == expected["instruction_sha256"]
            and atlas["first_policy_query"]["noise"]["seed"] == expected["first_chunk_flow_seed"],
            "committed policy and instruction evidence differs from the locked request")
    server = reference.read_json(journal.root / "server-source.json")
    require(all(server.get(key) == value for key, value in server_expected.items()), "committed server identity has changed")


def evaluate_one(reference, evaluator, client_type, cli, journal, expected, server_expected):
    task = cli.tasks[0]
    config, video_size = reference.task_config(evaluator, cli, task)
    env_type = locked_env_class(reference, expected)
    attempt = uuid.uuid4().hex[:12]
    env = env_type(evaluator.class_decorator(task), evaluator, journal, task, attempt, config)
    env.finished_before_attempt = expected["setup_episode_index"]
    require(env.start_seed == expected["actual_seed"], "local continuation cursor would change the locked seed")
    adapter = sys.modules[reference.POLICY_MODULE]
    original_evaluate = adapter.eval
    paired_evaluate = paired.query_hook(reference, False)

    def traced_evaluate(current_env, connection, observation):
        current_env.keep_camera_frame(observation)
        paired_evaluate(current_env, connection, observation)

    adapter.eval = traced_evaluate
    raw = None
    try:
        with reference.deadline(cli.connect_timeout, "locked policy connection"):
            raw = client_type(host="127.0.0.1", port=cli.port)
        connection = GuardedConnection(raw, env, expected, server_expected, reference)
        metadata = connection.checked_metadata()
        server_path = journal.root / "server-source.json"
        if server_path.is_file():
            previous = read_object(server_path)
            require(all(previous.get(key) == value for key, value in server_expected.items()),
                    "archived model identity changed across locked replay attempts")
        else:
            reference.atomic_json(server_path, metadata)
        env.event("policy_connected", metadata=metadata, starting_seed=env.start_seed)
        try:
            evaluator.eval_policy(task, env, config, connection, env.start_seed, test_num=100,
                                  video_size=video_size, instruction_type=cli.instruction_type)
        except reference.QuotaReached:
            require(len(journal.records[task]) == 1, "the official loop stopped without its locked rollout")
        audit_commit(reference, journal, expected, server_expected)
    except (Exception, reference.ExpertInfrastructureError, LockedSceneMismatch, SystemExit) as error:
        reference.append_event(journal.root / "infra_errors.jsonl", "infrastructure_error", **env.context(),
                               stage=env.stage, error_type=type(error.__cause__ or error).__name__, message=str(error),
                               false_start=not env.action_count if hasattr(env, "action_count") else True,
                               traceback=traceback.format_exc())
        raise RuntimeError("private locked evaluation did not commit a usable rollout") from error
    finally:
        adapter.eval = original_evaluate
        env.cleanup()
        if raw is not None:
            with contextlib.suppress(Exception):
                raw._ws.close()


@contextlib.contextmanager
def private_log(path):
    with path.open("a", encoding="utf-8", buffering=1) as stream:
        saved_fds = {fd: os.dup(fd) for fd in (1, 2)}
        try:
            for fd in saved_fds:
                os.dup2(stream.fileno(), fd)
            with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
                yield
        finally:
            for fd, saved in saved_fds.items():
                os.dup2(saved, fd)
                os.close(saved)


def run_locked(cli):
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("the official RoboTwin video encoder is unavailable")
    catalog = paired.task_catalog(cli.robotwin_root)
    commitment, receipt, scene, expected = load_assignment(cli, set(catalog))
    reference = paired.load_phase1(WSP / "phase1/phase1_eval.py")
    cli.tasks = [scene["task"]]
    cli.seed = window(scene["actual_seed"])
    cli.setting, cli.instruction_type = scene["condition"]["setting"], scene["condition"]["instruction_type"]
    cli.episode_index = expected["setup_episode_index"]
    cli.checkpoint_revision = reference.CHECKPOINT_REVISION
    cli.episodes = 100
    live = source_protocol(reference, cli)
    require(live == receipt["protocol"], "live simulator, policy adapter or assets differ from the private precheck source protocol")
    cli.episodes = 1
    cli.output_dir = (cli.output_root / commitment["study_id"] / cli.split / cli.arm / expected["expert_receipt_sha256"])
    cli.output_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    require(not stat.S_IMODE(cli.output_dir.stat().st_mode) & 0o077, "locked result directory requires owner-only access")
    identity = paired.artifact_identity(cli.arm, expected["model_sha256"])
    server_expected = {**identity, "lingbot_commit": reference.LINGBOT_REVISION, "policy_precision": "bfloat16"}
    protocol = {**live, "locked_scene_schema": SCHEMA, "evaluation_purpose": "locked_scene",
                "split": cli.split, "arm": identity, "offline_policy_request": False, "video_encoder": "official RoboTwin",
                "checkpoint": reference.CHECKPOINT if cli.arm == "original" else cli.arm,
                "checkpoint_revision_expected_on_server": (reference.CHECKPOINT_REVISION if cli.arm == "original"
                                                           else "sha256:" + expected["model_sha256"]),
                "original_reference_sha256": paired.SOURCE_SHA,
                "episodes_per_task": 1, "initial_candidate_seed": scene["actual_seed"],
                "study_commitment_sha256": commitment["commitment_sha256"], "candidate_lock_sha256": cli.expect_candidate_lock,
                "expert_receipt_sha256": expected["expert_receipt_sha256"], "precheck_protocol_sha256": receipt["protocol_sha256"],
                "precheck_requested_seed": scene["requested_seed"], "locked_runner_sha256": paired.hash_file(Path(__file__).resolve()),
                "atlas_runner_sha256": paired.hash_file(Path(__file__).with_name("run_baseline.py").resolve()),
                "telemetry_sha256": paired.hash_file(Path(__file__).with_name("telemetry.py").resolve())}
    with reference.run_lock(cli.output_dir), private_log(cli.output_dir / "evaluator.log"):
        try:
            journal = reference.Journal(cli, protocol)
            if not journal.records[scene["task"]]:
                start = Path.cwd()
                try:
                    evaluator, client_type = reference.load_evaluator(cli)
                    evaluate_one(reference, evaluator, client_type, cli, journal, expected, server_expected)
                finally:
                    os.chdir(start)
            else:
                audit_commit(reference, journal, expected, server_expected)
            require(journal.summary(), "the locked episode remains incomplete")
        except (Exception, SystemExit):
            traceback.print_exc()
            raise


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("private", "public", "scene-receipt", "lingbot-root", "robotwin-root", "output-root"):
        parser.add_argument("--" + name, required=True, type=lambda value: Path(value).resolve())
    parser.add_argument("--expect-candidate-lock", required=True)
    parser.add_argument("--split", choices=("held_out", "regression"), required=True)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--port", type=int, default=8040)
    parser.add_argument("--texture-receipt", type=lambda value: Path(value).resolve())
    cli = parser.parse_args()
    if not is_sha256(cli.expect_candidate_lock) or not 1 <= cli.port <= 65535:
        parser.error("provide the frozen candidate lock SHA-256 and a valid loopback port")
    if cli.texture_receipt is None:
        cli.texture_receipt = cli.robotwin_root.parent / "failure_atlas/official_randomized_textures.json"
    cli.connect_timeout = 120
    cli.inference_timeout = 180
    return cli


def main():
    cli = parse_args()
    previous_umask = os.umask(0o077)
    try:
        run_locked(cli)
    except (Exception, SystemExit) as error:
        sys.stderr.write(f"Private locked RoboTwin evaluation failed ({type(error).__name__}).\n")
        return 1
    finally:
        os.umask(previous_umask)
    print("Private locked RoboTwin rollout committed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
