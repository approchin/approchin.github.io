#!/usr/bin/env python3
"""Record one accepted RoboTwin scene and stop before its first policy call.

Run in the pinned RoboTwin simulation environment, with its assets already
available. The official evaluator runs expert screening, repeats the accepted
setup and renders its normal first observation. An offline sink intercepts the
actual Phase 1/2 policy request. The resulting owner-readable receipt is input
to split_manifest.py. Keep the command and simulator logs with the evaluator.
"""

import argparse
import contextlib
import hashlib
import os
from pathlib import Path
import sys
import tempfile
import traceback
from types import SimpleNamespace

from prepare_randomized import MANIFEST_SHA, REVISION as TEXTURE_REVISION, verify_existing
from split_manifest import (MAX_RUN_SEED, SCENE, WINDOW_SIZE, condition_from_run, integer,
                            normalize_scene, timestamp, window, write_exclusive)
from summarize import INPUT_HASH_KEYS, digest_json, read_object, require


WSP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WSP / "phase2"))
import paired_eval as paired


class ObservationCaptured(BaseException):
    """Leave the official loop before returning a policy response or action."""


def input_digests(request):
    import numpy as np

    require(set(request) == INPUT_HASH_KEYS | {"task", "wsp_noise_seed"}, "unexpected initial policy input keys")
    digests = {}
    for key in sorted(INPUT_HASH_KEYS):
        value = np.asarray(request[key])
        if key == "observation.state":
            require(value.shape == (14,) and np.issubdtype(value.dtype, np.number) and bool(np.isfinite(value).all()),
                    "initial joint observation has invalid shape or values")
        else:
            require(value.size > 0 and value.ndim == 3 and value.shape[2] == 3 and value.dtype == np.uint8,
                    "initial RGB observation has invalid shape or encoding")
        digests[key] = hashlib.sha256(value.tobytes()).hexdigest()
    return digests


def capture_initial_request(reference, evaluator, cli, config, video_size, temporary):
    rejected = []

    def event(name, **fields):
        if name == "expert_rejected":
            rejected.append({"seed": fields["seed"], "reason": fields["reason"]})

    task = cli.tasks[0]
    journal = SimpleNamespace(root=temporary, initial_seed=cli.requested_seed, cli=cli,
                              records={task: []}, event=event)

    class PreflightEnv(paired.paired_env_class(reference)):
        @property
        def eval_video_path(self):
            # RoboTwin's optional recorder runs between scene setup and policy reset.
            return None

        def start_candidate(self, seed):
            last_candidate = min(self.requested_seed + 199, 2**32 - 1)
            require(window(seed) == cli.seed and integer(seed, self.requested_seed, last_candidate),
                    "official expert preflight exhausted the permitted candidate window")
            super().start_candidate(seed)

        def play_once(self):
            try:
                return super().play_once()
            except reference.ExpertInfrastructureError as error:
                cause = error.__cause__
                # Match the existing Phase 3 expert-only selector's known rejection.
                if isinstance(cause, (AssertionError, ValueError)) and str(cause) == "target_pose cannot be None for move action.":
                    self.rejected_reason = str(cause)
                    raise cause
                raise

        def take_action(self, *_args, **_kwargs):
            raise RuntimeError("a policy action reached the offline preflight wrapper")

    env = PreflightEnv(evaluator.class_decorator(task), evaluator, journal, task, "preflight", config)
    env.finished_before_attempt = cli.episode_index
    adapter = sys.modules[reference.POLICY_MODULE]
    previous_hooks = adapter.eval, adapter.reset_model
    reset_count = 0
    receipt = None

    class OfflineRequestSink:
        def infer(self, request):
            nonlocal receipt
            require(reset_count == 1 and env.take_action_cnt == 0 and env.action_count == 0 and env.seed is not None,
                    "the request is outside the accepted scene's first observation")
            hashes = input_digests(request)
            instruction = request["task"]
            require(isinstance(instruction, str) and instruction == env.prompt and instruction.strip(),
                    "the initial request is missing its official instruction")
            flow_seed = paired.derived_seed("flow", task, env.seed, 0)
            require(request["wsp_noise_seed"] == flow_seed, "the initial request has an unexpected flow seed")
            receipt = {"actual_seed": env.seed, "policy_calls": 0, "offline_reset_hook_calls": reset_count,
                       "policy_actions": 0, "initial_input_sha256": hashes, "first_chunk_flow_seed": flow_seed,
                       "instruction_sha256": hashlib.sha256(instruction.encode()).hexdigest(),
                       "fingerprints": {"initial_head_rgb_sha256": hashes["observation.images.cam_high"],
                                        "initial_observation_sha256": digest_json(hashes)}}
            raise ObservationCaptured()

    sink = OfflineRequestSink()

    def offline_reset(model):
        nonlocal reset_count
        require(model is sink and reset_count == 0 and env.directory is not None and env.take_action_cnt == 0,
                "the reset hook occurred outside the accepted scene setup")
        reset_count += 1

    adapter.eval = paired.query_hook(reference, False)
    adapter.reset_model = offline_reset
    try:
        evaluator.eval_policy(task, env, config, sink, cli.requested_seed, test_num=100,
                              video_size=video_size, instruction_type=cli.instruction_type)
    except ObservationCaptured:
        require(receipt is not None, "the offline capture completed without a request receipt")
        return {**receipt, "expert_rejections": rejected}
    except reference.ExpertInfrastructureError as error:
        raise RuntimeError("official scene preflight encountered an infrastructure error") from error
    finally:
        adapter.eval, adapter.reset_model = previous_hooks
        env.cleanup()
    raise RuntimeError("the official evaluator returned before the first policy input was reached")


def source_protocol(reference, cli):
    protocol = reference.run_protocol(cli)
    protocol.update({"official_catalog_sha256": paired.CATALOG_SHA, "pair_protocol": paired.PAIR_PROTOCOL,
                     "paired_runner_sha256": paired.hash_file(Path(paired.__file__).resolve()),
                     "preflight_runner_sha256": paired.hash_file(Path(__file__).resolve()),
                     "offline_policy_request": True, "video_encoder": "disabled for preflight",
                     "setup_episode_index": cli.episode_index, "python_hash_seed": os.environ.get("PYTHONHASHSEED")})
    if cli.setting == "demo_randomized":
        textures = cli.robotwin_root / "assets/background_texture/unseen"
        require(read_object(cli.texture_receipt).get("revision") == TEXTURE_REVISION,
                "unexpected official Randomized texture revision")
        verify_existing(textures, cli.texture_receipt)
        protocol.update({"randomized_asset_revision": TEXTURE_REVISION,
                         "randomized_texture_manifest_sha256": MANIFEST_SHA})
    return protocol


def precheck(cli):
    require(not cli.output.exists(), "the private receipt already exists")
    catalog = paired.task_catalog(cli.robotwin_root)
    require(cli.task in catalog, "unknown official RoboTwin task")
    reference = paired.load_phase1(WSP / "phase1/phase1_eval.py")
    cli.checkpoint_revision = reference.CHECKPOINT_REVISION
    protocol = source_protocol(reference, cli)
    condition = condition_from_run(protocol)
    start = Path.cwd()
    try:
        evaluator, _websocket_client_type = reference.load_evaluator(cli)
        config, video_size = reference.task_config(evaluator, cli, cli.task)
        with tempfile.TemporaryDirectory(prefix="wsp-scene-preflight-") as temporary:
            captured = capture_initial_request(reference, evaluator, cli, config, video_size, Path(temporary))
    finally:
        os.chdir(start)
    scene = {"schema": SCENE, "task": cli.task, "condition": condition, "requested_seed": cli.requested_seed,
             "expert_accepted": True, "recorded_utc": timestamp(), **captured,
             "protocol": protocol, "protocol_sha256": digest_json(protocol)}
    normalize_scene(scene, set(catalog))
    write_exclusive(cli.output, scene)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("lingbot-root", "robotwin-root", "output"):
        parser.add_argument(f"--{name}", required=True, type=lambda value: Path(value).resolve())
    parser.add_argument("--task", required=True)
    parser.add_argument("--requested-seed", required=True, type=int, help="Private candidate seed in an official 100,000-seed block")
    parser.add_argument("--episode-index", type=int, default=0, help="Zero-based setup index to use for later replay")
    parser.add_argument("--setting", choices=("demo_clean", "demo_randomized"), default="demo_randomized")
    parser.add_argument("--instruction-type", choices=("seen", "unseen"), default="unseen")
    parser.add_argument("--texture-receipt", type=lambda value: Path(value).resolve())
    parser.add_argument("--private-log", type=lambda value: Path(value).resolve(),
                        help="Optional owner-readable simulator log in the evaluator's private directory")
    cli = parser.parse_args()
    cli.seed = window(cli.requested_seed)
    if not integer(cli.seed, 0, MAX_RUN_SEED) or not 0 <= cli.episode_index < 100 or not 0 <= cli.requested_seed < 2**32:
        parser.error("requested seed or episode index is outside the official supported range")
    if cli.texture_receipt is None:
        cli.texture_receipt = cli.robotwin_root.parent / "failure_atlas/official_randomized_textures.json"
    if cli.private_log == cli.output:
        parser.error("receipt and private log must use different files")
    cli.tasks = [cli.task]
    cli.episodes = 100
    cli.inference_timeout = 180
    return cli


def main():
    cli = parse_args()
    try:
        with contextlib.ExitStack() as stack:
            if cli.private_log:
                descriptor = os.open(cli.private_log, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                log = stack.enter_context(os.fdopen(descriptor, "w", encoding="utf-8"))
            else:
                log = stack.enter_context(open(os.devnull, "w", encoding="utf-8"))
            with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                try:
                    precheck(cli)
                except (Exception, SystemExit):
                    traceback.print_exc(file=log)
                    raise
    except (Exception, SystemExit) as error:
        sys.stderr.write(f"Private RoboTwin preflight failed ({type(error).__name__}).\n")
        return 1
    print("Private RoboTwin scene receipt written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
