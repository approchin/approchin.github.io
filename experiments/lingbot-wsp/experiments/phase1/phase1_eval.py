#!/usr/bin/env python3
"""Trace the official RoboTwin evaluator with the original LingBot-VLA release server.

Run in the RoboTwin Python environment. Start the pinned LingBot `_rep` server
separately with its release checkpoint, --use_length 50 and default chunk_ret.
Use a separate output directory for a smoke run. Re-run the original command
to resume after the last committed episode or retry an interrupted scene.
"""

import argparse
import contextlib
from datetime import datetime, timezone
import errno
import fcntl
import hashlib
import importlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import traceback
import types
import uuid


LINGBOT_REVISION = "fbf10a91df806cb8a5807f8fe1052dc7c6d1d3ef"
ROBOTWIN_REVISION = "13c3c47ff4312dd62484bcd51be034af55c062d1"
CHECKPOINT = "robbyant/lingbot-vla-4b-posttrain-robotwin"
CHECKPOINT_REVISION = "3e0c7c476bde3daaac00f79f3741a292a299f60a"
POLICY_MODULE = "wsp_phase1_lingbot"
ACTION_CHUNK_SIZE = 50
ACTION_DIMENSION = 14


class QuotaReached(BaseException):
    """Leave the official loop at an episode boundary without an extra rollout."""


class ExpertInfrastructureError(BaseException):
    """Prevent RoboTwin's broad expert exception handler from skipping this seed."""


def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def json_default(value):
    return value.tolist()


def atomic_json(path, data):
    temp = path.with_suffix(".json.tmp")
    with temp.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, default=json_default, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def append_event(path, event, **fields):
    record = {"time_utc": timestamp(), "event": event, **fields}
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, default=json_default, ensure_ascii=False, allow_nan=False) + "\n")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def restore_rng(state):
    if state is not None:
        version, values, next_normal = state
        random.setstate((version, tuple(values), next_normal))


def vector(values):
    result = []
    for value in values:
        number = float(value)
        result.append(number if math.isfinite(number) else str(number))
    return result


@contextlib.contextmanager
def deadline(seconds, operation):
    def expired(_signum, _frame):
        raise TimeoutError(f"{operation} exceeded {seconds:g} seconds")

    previous = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


@contextlib.contextmanager
def run_lock(output_dir):
    with contextlib.ExitStack() as stack:
        handle = stack.enter_context((output_dir / ".evaluation.lock").open("a", encoding="utf-8"))
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            if error.errno not in (errno.ENOSYS, errno.ENOTSUP):
                raise
            # Drive FUSE can lack flock. Keep launches on that host serialized.
            key = hashlib.sha256(str(output_dir).encode()).hexdigest()
            local_lock = Path(tempfile.gettempdir()) / f"wsp-phase1-{key}.lock"
            handle = stack.enter_context(local_lock.open("a", encoding="utf-8"))
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lingbot-root", type=Path, required=True)
    parser.add_argument("--robotwin-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", default=["click_bell", "hanging_mug", "open_microwave"])
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--setting", choices=("demo_clean", "demo_randomized"), default="demo_clean")
    parser.add_argument("--instruction-type", choices=("seen", "unseen"), default="unseen")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8006)
    parser.add_argument("--checkpoint-revision", default=CHECKPOINT_REVISION)
    parser.add_argument("--attempts", type=int, default=3, help="Maximum attempts per task on infrastructure errors")
    parser.add_argument("--connect-timeout", type=float, default=120)
    parser.add_argument("--inference-timeout", type=float, default=180)
    cli = parser.parse_args()
    if not 1 <= cli.episodes <= 100 or not 0 <= cli.seed <= 42948:
        parser.error("--episodes must be between 1 and 100 and --seed between 0 and 42948")
    if len(set(cli.tasks)) != len(cli.tasks) or any(not re.fullmatch(r"[a-z][a-z0-9_]*", task) for task in cli.tasks):
        parser.error("--tasks must contain distinct RoboTwin task names")
    if cli.attempts < 1 or min(cli.connect_timeout, cli.inference_timeout) <= 0 or not 1 <= cli.port <= 65535:
        parser.error("invalid attempts, timeout or port")
    for name in ("lingbot_root", "robotwin_root", "output_dir"):
        setattr(cli, name, getattr(cli, name).resolve())
    return cli


def run_protocol(cli):
    roots = ((cli.lingbot_root, LINGBOT_REVISION), (cli.robotwin_root, ROBOTWIN_REVISION))
    for root, revision in roots:
        actual = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
        if actual != revision:
            raise RuntimeError(f"{root} is at {actual}, expected {revision}")
    robotwin_files = [
        "script/eval_policy.py",
        "envs/_base_task.py",
        "envs/robot/robot.py",
        "description/utils/generate_episode_instructions.py",
        f"task_config/{cli.setting}.yml",
        "task_config/_eval_step_limit.yml",
        "task_config/_embodiment_config.yml",
        "task_config/_camera_config.yml",
    ]
    for task in cli.tasks:
        robotwin_files.extend((f"envs/{task}.py", f"description/task_instruction/{task}.json"))
    lingbot_files = [
        "deploy/lingbot_robotwin_policy_rep.py",
        "deploy/websocket_policy_server.py",
        "deploy/websocket_client_policy.py",
        "deploy/msgpack_numpy.py",
        "assets/norm_stats/robotwin_all_new.json",
    ]
    for root, paths in ((cli.lingbot_root, lingbot_files), (cli.robotwin_root, robotwin_files)):
        changed = subprocess.check_output(["git", "-C", str(root), "diff", "HEAD", "--name-only", "--", *paths], text=True)
        if changed:
            raise RuntimeError(f"Modified release inputs in {root}:\n{changed.rstrip()}")
    return {
        "schema_version": 1,
        "checkpoint": CHECKPOINT,
        "checkpoint_revision_expected_on_server": cli.checkpoint_revision,
        "lingbot_git": LINGBOT_REVISION,
        "robotwin_git": ROBOTWIN_REVISION,
        "lingbot_file_sha256": {
            name: hashlib.sha256((cli.lingbot_root / name).read_bytes()).hexdigest() for name in lingbot_files
        },
        "robotwin_file_sha256": {
            name: hashlib.sha256((cli.robotwin_root / name).read_bytes()).hexdigest() for name in robotwin_files
        },
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "tasks": cli.tasks,
        "episodes_per_task": cli.episodes,
        "run_seed": cli.seed,
        "initial_candidate_seed": 100000 * (1 + cli.seed),
        "task_setting": cli.setting,
        "instruction_type": cli.instruction_type,
        "official_instruction_pool_size": 100,
        "policy_action_chunk_size": ACTION_CHUNK_SIZE,
        "video_source": "Official RoboTwin head-camera MP4. Reuses the last policy observation between queries.",
        "joint_order": "left arm 6, left gripper, right arm 6, right gripper",
        "trajectory_steps": "One row per completed RoboTwin take_action call. Actual arm positions use simulator qpos. "
                            "Both state vectors use the RoboTwin normalized gripper values.",
    }


def load_evaluator(cli):
    os.chdir(cli.robotwin_root)
    sys.path.insert(0, str(cli.robotwin_root))
    sys.path.insert(0, str(cli.lingbot_root))
    client = importlib.import_module("deploy.websocket_client_policy").WebsocketClientPolicy
    spec = importlib.util.spec_from_file_location("robotwin_eval", cli.robotwin_root / "script/eval_policy.py")
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    # RoboTwin discovers policy-specific eval/reset hooks by importing policy_name.
    adapter = types.ModuleType(POLICY_MODULE)
    adapter.eval = evaluate_chunk
    adapter.reset_model = lambda connection: timed_reset(connection, cli.inference_timeout)
    sys.modules[POLICY_MODULE] = adapter
    return evaluator, client


def task_config(evaluator, cli, task):
    def load(path):
        with Path(path).open(encoding="utf-8") as stream:
            return evaluator.yaml.load(stream, Loader=evaluator.yaml.FullLoader)

    config = load(Path("task_config") / f"{cli.setting}.yml")
    if config["embodiment"] != ["aloha-agilex"]:
        raise ValueError(f"Unexpected RoboTwin embodiment: {config['embodiment']}")
    embodiment = load(Path(evaluator.CONFIGS_PATH) / "_embodiment_config.yml")
    robot_file = embodiment["aloha-agilex"]["file_path"]
    camera = evaluator.get_camera_config(config["camera"]["head_camera_type"])
    config.update(
        task_name=task,
        task_config=cli.setting,
        ckpt_setting=CHECKPOINT,
        policy_name=POLICY_MODULE,
        left_robot_file=robot_file,
        right_robot_file=robot_file,
        dual_arm_embodied=True,
        left_embodiment_config=evaluator.get_embodiment_config(robot_file),
        right_embodiment_config=evaluator.get_embodiment_config(robot_file),
        head_camera_w=camera["w"],
        head_camera_h=camera["h"],
    )
    if not config["eval_video_log"]:
        raise ValueError(f"RoboTwin video is disabled in {cli.setting}")
    return config, f"{camera['w']}x{camera['h']}"


class Journal:
    def __init__(self, cli, protocol):
        self.cli = cli
        self.root = cli.output_dir
        self.initial_seed = protocol["initial_candidate_seed"]
        identity_path = self.root / "run.json"
        if identity_path.is_file():
            saved_protocol = read_json(identity_path)["protocol"]
            if saved_protocol != protocol:
                raise ValueError(f"Run protocol differs from {identity_path}. Use the original run arguments and source.")
        else:
            atomic_json(identity_path, {"started_utc": timestamp(), "protocol": protocol})
        self.records = {task: self.load_records(task) for task in cli.tasks}

    def load_records(self, task):
        records = []
        next_seed = self.initial_seed
        for path in sorted((self.root / task / "rollouts").glob("*/episode.json")):
            record = read_json(path)
            if record["task"] != task or record["episode_index"] != len(records):
                raise ValueError(f"Unexpected committed episode index in {path}")
            if record["requested_seed"] != next_seed or record["actual_seed"] < next_seed:
                raise ValueError(f"Unexpected committed seed in {path}")
            for key in ("video", "trajectory"):
                artifact = self.root / record[key]
                if not artifact.is_file() or artifact.stat().st_size == 0:
                    raise ValueError(f"Missing or empty committed artifact: {artifact}")
            records.append(record)
            next_seed = record["actual_seed"] + 1
        return records

    def event(self, name, **fields):
        append_event(self.root / "stages.jsonl", name, **fields)

    def summary(self):
        tasks = {}
        for task, records in self.records.items():
            successes = sum(row["official_success"] for row in records)
            scored = len(records)
            tasks[task] = {"target": self.cli.episodes, "scored": scored, "successes": successes,
                           "failures": scored - successes, "success_rate": successes / scored if scored else None}
        scored = sum(row["scored"] for row in tasks.values())
        successes = sum(row["successes"] for row in tasks.values())
        complete = all(row["scored"] == row["target"] for row in tasks.values())
        atomic_json(self.root / "summary.json", {
            "updated_utc": timestamp(), "complete": complete, "tasks": tasks, "scored": scored,
            "successes": successes, "failures": scored - successes, "success_rate": successes / scored if scored else None,
        })
        return complete


class TracedEnv:
    """Observe the two setups, the official score counters and executed actions."""

    def __init__(self, env, evaluator, journal, task, attempt_id, config):
        self.env = env
        self.unstable = evaluator.UnStableError
        self.journal = journal
        self.task = task
        self.attempt_id = attempt_id
        self.clear_cache_freq = config["clear_cache_freq"]
        self.completed = journal.records[task]
        self.finished_before_attempt = len(self.completed)
        self.task_dir = journal.root / task
        self.task_dir.mkdir(exist_ok=True)
        self.state_path = self.task_dir / "resume.json"
        last = self.completed[-1] if self.completed else None
        self.requested_seed = last["actual_seed"] + 1 if last else journal.initial_seed
        self.start_seed = self.requested_seed
        self.resume_rng = last["python_random_state_after"] if last else None
        if self.state_path.exists():
            resume = read_json(self.state_path)
            if resume["episode_index"] == len(self.completed):
                if resume["requested_seed"] != self.requested_seed:
                    raise ValueError(f"Inconsistent resume state in {self.state_path}")
                self.start_seed = resume["candidate_seed"]
                self.resume_rng = resume["python_random_state_before"]
        self.seed = None
        self.directory = None
        self.timeline = None
        self.encoder = None
        self.scene_open = False
        self.expert_info = None
        self.rejected_reason = None
        self.stage = "prepared"
        self.official_suc = 0

    def __getattr__(self, name):
        return getattr(self.env, name)

    @property
    def suc(self):
        return self.env.suc

    @suc.setter
    def suc(self, value):
        self.env.suc = value

    @property
    def test_num(self):
        return self.env.test_num

    @test_num.setter
    def test_num(self, value):
        self.env.test_num = value

    def event(self, name, **fields):
        self.journal.event(name, task=self.task, attempt_id=self.attempt_id, seed=self.seed, **fields)

    def setup_demo(self, now_ep_num, seed, **config):
        # The second call with the same seed occurs only after expert acceptance.
        try:
            if self.seed != seed:
                self.start_candidate(seed)
            else:
                self.start_rollout()
                config["eval_video_save_dir"] = self.directory
            self.scene_open = True
            result = self.env.setup_demo(now_ep_num=now_ep_num + self.finished_before_attempt, seed=seed, **config)
            if self.directory is not None:
                self.stage = "instruction"
            return result
        except self.unstable as error:
            if self.directory is None:
                self.rejected_reason = str(error)
            raise
        except Exception as error:
            raise ExpertInfrastructureError(str(error)) from error

    def start_candidate(self, seed):
        if len(self.completed) >= self.journal.cli.episodes:
            raise QuotaReached()
        if self.seed is not None:
            self.event("expert_rejected", reason=self.rejected_reason or "expert_plan_or_success_check")
        self.seed = seed
        self.stage = "expert_setup"
        self.candidate_started_at = time.monotonic()
        self.rejected_reason = None
        if seed - self.requested_seed >= 200:
            raise RuntimeError(f"RoboTwin exhausted the 200-candidate infrastructure guard at scene {seed}")
        atomic_json(self.state_path, {
            "episode_index": len(self.completed), "requested_seed": self.requested_seed, "candidate_seed": seed,
            "python_random_state_before": random.getstate(),
        })

    def play_once(self):
        self.stage = "expert_play"
        try:
            result = self.env.play_once()
        except self.unstable as error:
            self.rejected_reason = str(error)
            raise
        except Exception as error:
            raise ExpertInfrastructureError(str(error)) from error
        self.expert_info = result.get("info")
        return result

    def start_rollout(self):
        self.stage = "rollout_setup"
        self.started_at = time.monotonic()
        self.started_utc = timestamp()
        index = len(self.completed)
        self.directory = self.task_dir / "rollouts" / f"{index:03d}_seed{self.seed}_{self.attempt_id}"
        self.directory.mkdir(parents=True)
        self.prompt = None
        self.initial_head_rgb_sha256 = None
        self.action_count = 0
        self.chunk_index = 0
        self.timeline = (self.directory / "trajectory.jsonl").open("w", encoding="utf-8", buffering=65536)
        self.event("expert_accepted", episode_index=index, requested_seed=self.requested_seed,
                   expert_elapsed_s=round(self.started_at - self.candidate_started_at, 3))

    def context(self):
        return {
            "task": self.task, "episode_index": len(self.completed), "run_seed": self.journal.cli.seed,
            "requested_seed": self.requested_seed, "actual_seed": self.seed if self.directory else None,
            "setting": self.journal.cli.setting, "instruction_type": self.journal.cli.instruction_type,
            "instruction": getattr(self, "prompt", None) if self.directory else None,
            "scene_parameters": self.expert_info if self.directory else None, "attempt_id": self.attempt_id,
        }

    def set_instruction(self, instruction):
        self.env.set_instruction(instruction=instruction)
        self.prompt = str(instruction)
        atomic_json(self.directory / "input.json", self.context())
        self.event("rollout_started", episode_index=len(self.completed), instruction=self.prompt)
        self.stage = "video_start"

    def _set_eval_video_ffmpeg(self, encoder):
        self.encoder = encoder
        self.env._set_eval_video_ffmpeg(encoder)
        self.stage = "policy_reset"

    def get_obs(self):
        self.stage = "observation"
        return self.env.get_obs()

    def get_instruction(self):
        return self.env.get_instruction()

    def log_step(self, record):
        record["elapsed_s"] = round(time.monotonic() - self.started_at, 6)
        self.timeline.write(json.dumps(record, default=json_default, ensure_ascii=False, allow_nan=False) + "\n")

    def take_action(self, action):
        self.stage = "execute_action"
        before = self.take_action_cnt
        started = time.monotonic()
        self.env.take_action(action)
        after = self.take_action_cnt
        if after > before:
            robot = self.env.robot
            self.action_count += 1
            self.log_step({
                "event": "executed_action", "timestep": before, "chunk_index": self.chunk_index,
                "action": vector(action),
                "state_after": vector(robot.get_left_arm_jointState() + robot.get_right_arm_jointState()),
                "actual_joint_state_after": vector(robot.get_left_arm_real_jointState() + robot.get_right_arm_real_jointState()),
                "official_eval_success": bool(self.eval_success), "duration_s": round(time.monotonic() - started, 6),
            })

    def _del_eval_video_ffmpeg(self):
        self.stage = "video_finalize"
        with deadline(60, "RoboTwin video finalization"):
            self.env._del_eval_video_ffmpeg()
        if self.encoder.returncode != 0:
            raise RuntimeError(f"Official RoboTwin video encoder returned {self.encoder.returncode}")

    def close_env(self, clear_cache=False):
        self.stage = "expert_close" if self.directory is None else "rollout_close"
        try:
            if self.directory is not None:
                # Preserve the upstream cache cadence on a resumed episode index.
                clear_cache = (len(self.completed) + 2) % self.clear_cache_freq == 0
            self.env.close_env(clear_cache=clear_cache)
        except Exception as error:
            raise ExpertInfrastructureError(str(error)) from error
        self.scene_open = False
        if self.directory is not None:
            self.commit_rollout()

    def commit_rollout(self):
        self.stage = "commit_rollout"
        success = self.env.suc - self.official_suc
        if success not in (0, 1) or bool(success) != bool(self.env.eval_success):
            raise RuntimeError("RoboTwin official success flag and counter disagree")
        if self.action_count != self.take_action_cnt or not self.action_count or self.prompt is None:
            raise RuntimeError("Incomplete official rollout trajectory")
        self.timeline.flush()
        os.fsync(self.timeline.fileno())
        self.timeline.close()
        self.timeline = None
        official_video = self.directory / f"episode{self.test_num}.mp4"
        if not official_video.is_file() or official_video.stat().st_size == 0:
            raise RuntimeError(f"Official RoboTwin video is missing: {official_video}")
        official_video.replace(self.directory / "video.mp4")
        record = {
            **self.context(), "started_utc": self.started_utc, "completed_utc": timestamp(),
            "official_success": bool(success), "timesteps": self.action_count, "step_limit": int(self.step_lim),
            "elapsed_s": round(time.monotonic() - self.started_at, 3), "policy_queries": self.chunk_index,
            "initial_head_rgb_sha256": self.initial_head_rgb_sha256,
            "video": str((self.directory / "video.mp4").relative_to(self.journal.root)),
            "trajectory": str((self.directory / "trajectory.jsonl").relative_to(self.journal.root)),
            "python_random_state_after": random.getstate(),
        }
        atomic_json(self.directory / "episode.json", record)
        self.completed.append(record)
        self.official_suc = self.env.suc
        self.requested_seed = self.seed + 1
        self.directory = None
        self.seed = None
        self.encoder = None
        self.journal.event("episode_committed", task=self.task, attempt_id=self.attempt_id, seed=record["actual_seed"],
                           episode_index=record["episode_index"], official_success=bool(success),
                           elapsed_s=record["elapsed_s"], timesteps=self.action_count)
        self.journal.summary()

    def cleanup(self):
        if self.timeline is not None:
            with contextlib.suppress(Exception):
                self.timeline.close()
        if self.encoder is not None and self.encoder.poll() is None:
            with contextlib.suppress(Exception):
                self.encoder.stdin.close()
            with contextlib.suppress(Exception):
                self.encoder.wait(timeout=10)
            if self.encoder.poll() is None:
                with contextlib.suppress(Exception):
                    self.encoder.kill()
                    self.encoder.wait(timeout=10)
        if self.scene_open:
            with contextlib.suppress(Exception):
                self.env.close_env(clear_cache=True)


def timed_reset(connection, timeout):
    with deadline(timeout, "LingBot-VLA policy reset"):
        connection.reset("aloha-agilex")


def evaluate_chunk(env, connection, observation):
    env.stage = "policy_inference"
    cameras = observation["observation"]
    state = observation["joint_action"]["vector"]
    started = time.monotonic()
    with deadline(env.journal.cli.inference_timeout, "LingBot-VLA inference"):
        result = connection.infer({
            "observation.images.cam_high": cameras["head_camera"]["rgb"],
            "observation.images.cam_left_wrist": cameras["left_camera"]["rgb"],
            "observation.images.cam_right_wrist": cameras["right_camera"]["rgb"],
            "observation.state": state,
            "task": env.get_instruction(),
        })
    actions = result["action"]
    if actions.shape != (ACTION_CHUNK_SIZE, ACTION_DIMENSION):
        raise ValueError(f"Unexpected LingBot-VLA _rep action shape: {actions.shape}")
    if env.chunk_index == 0:
        env.initial_head_rgb_sha256 = hashlib.sha256(cameras["head_camera"]["rgb"].tobytes()).hexdigest()
    env.log_step({"event": "policy_chunk", "timestep": env.take_action_cnt, "chunk_index": env.chunk_index,
                  "state": vector(state), "actions_returned": len(actions), "server_timing": result.get("server_timing"),
                  "round_trip_s": round(time.monotonic() - started, 6)})
    for action in actions:
        env.take_action(action)
        if env.eval_success:
            break
    env.chunk_index += 1
    env.timeline.flush()


def run_task(evaluator, client_class, journal, task):
    cli = journal.cli
    for attempt in range(1, cli.attempts + 1):
        if len(journal.records[task]) >= cli.episodes:
            return
        attempt_id = uuid.uuid4().hex[:12]
        journal.event("task_attempt_started", task=task, attempt=attempt, attempt_id=attempt_id, host=cli.host, port=cli.port)
        env = None
        connection = None
        try:
            config, video_size = task_config(evaluator, cli, task)
            env = TracedEnv(evaluator.class_decorator(task), evaluator, journal, task, attempt_id, config)
            env.stage = "policy_connect"
            with deadline(cli.connect_timeout, "LingBot-VLA connection"):
                connection = client_class(host=cli.host, port=cli.port)
            env.event("policy_connected", metadata=connection.get_server_metadata(), starting_seed=env.start_seed)
            restore_rng(env.resume_rng)
            # RoboTwin also uses test_num to size its prompt pool. Keep that at 100
            # and stop via the traced setup hook after the requested number is scored.
            evaluator.eval_policy(task, env, config, connection, env.start_seed, test_num=100,
                                  video_size=video_size, instruction_type=cli.instruction_type)
        except QuotaReached:
            pass
        except (Exception, ExpertInfrastructureError, SystemExit) as error:
            details = env.context() if env is not None else {"task": task, "attempt_id": attempt_id}
            stage = env.stage if env is not None else "task_setup"
            error_type = type(error.__cause__ or error).__name__
            details.update(candidate_seed=env.seed if env is not None else None, stage=stage,
                           error_type=error_type, message=str(error), traceback=traceback.format_exc())
            append_event(journal.root / "infra_errors.jsonl", "infrastructure_error", **details)
            journal.event("task_attempt_failed", task=task, attempt_id=attempt_id, attempt=attempt, stage=stage, message=str(error))
            print(details["traceback"], file=sys.stderr, flush=True)
        finally:
            if env is not None:
                env.cleanup()
            if connection is not None:
                with contextlib.suppress(Exception):
                    connection._ws.close()
        if len(journal.records[task]) >= cli.episodes:
            journal.event("task_completed", task=task, scored=len(journal.records[task]))
            return
        if attempt < cli.attempts:
            time.sleep(min(5 * attempt, 15))
    journal.event("task_attempts_exhausted", task=task, scored=len(journal.records[task]))


def main():
    cli = parse_args()
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required by the official RoboTwin evaluator")
    protocol = run_protocol(cli)
    cli.output_dir.mkdir(parents=True, exist_ok=True)
    with run_lock(cli.output_dir):
        journal = Journal(cli, protocol)
        if journal.summary():
            return 0
        session_id = uuid.uuid4().hex[:12]
        journal.event("run_started", session_id=session_id, python=sys.version, host=cli.host, port=cli.port)
        try:
            evaluator, client = load_evaluator(cli)
            for task in cli.tasks:
                run_task(evaluator, client, journal, task)
        except KeyboardInterrupt:
            journal.event("run_interrupted", session_id=session_id)
            return 130
        except (Exception, SystemExit) as error:
            append_event(journal.root / "infra_errors.jsonl", "infrastructure_error", stage="run_setup",
                         error_type=type(error).__name__, message=str(error), traceback=traceback.format_exc())
            raise
        finally:
            complete = journal.summary()
        journal.event("run_finished", session_id=session_id, complete=complete)
        return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
