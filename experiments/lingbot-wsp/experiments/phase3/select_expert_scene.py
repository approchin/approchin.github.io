"""Capture a resume record from official RoboTwin expert screening, before policy execution."""

import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace


PHASE2 = Path(__file__).resolve().parents[1] / "phase2"
sys.path.insert(0, str(PHASE2))
from paired_eval import CATALOG_SHA, hash_file, load_phase1, paired_env_class, task_catalog


class AcceptedScene(BaseException):
    """Leave the official evaluator at the second setup of an accepted scene."""


def select_scene(args):
    ref = load_phase1(args.phase1_runner)
    original = ref.read_json(args.reference_run / "run.json")["protocol"]
    if (args.task not in original["tasks"] or original["split"] != "dev"
            or original["arm"]["variant"] != "original"
            or original["official_catalog_sha256"] != CATALOG_SHA):
        raise ValueError("Use the original arm's pinned development protocol")
    if args.task not in task_catalog(args.robotwin_root):
        raise ValueError(f"Unknown official RoboTwin task: {args.task}")

    cli = SimpleNamespace(
        lingbot_root=args.lingbot_root, robotwin_root=args.robotwin_root, output_dir=args.reference_run,
        checkpoint_revision=ref.CHECKPOINT_REVISION, tasks=original["tasks"],
        seed=original["run_seed"], episodes=original["episodes_per_task"],
        setting=original["task_setting"], instruction_type=original["instruction_type"],
    )
    source = ref.run_protocol(cli)
    for key in ("runner_sha256", "robotwin_git", "lingbot_git", "robotwin_file_sha256", "lingbot_file_sha256"):
        if source[key] != original[key]:
            raise ValueError(f"Source check differs from the development run: {key}")

    existing = ref.Journal(cli, original).records[args.task]
    if not 0 <= args.keep_prefix <= len(existing) or args.keep_prefix >= cli.episodes:
        raise ValueError("Select a genuine committed prefix shorter than the planned evaluation")
    prefix = existing[:args.keep_prefix]
    initial = original["initial_candidate_seed"]
    requested = prefix[-1]["actual_seed"] + 1 if prefix else initial
    start = args.first_candidate if args.first_candidate is not None else requested
    if not requested <= start < requested + 200:
        raise ValueError("The requested candidate is outside the official continuation window")

    root = args.output.resolve()
    root.mkdir(parents=True)
    journal = SimpleNamespace(root=root, initial_seed=initial, cli=cli, records={args.task: prefix},
                              event=lambda name, **fields: ref.append_event(root / "expert_only.jsonl", name, **fields))
    official, _client = ref.load_evaluator(cli)
    config, video_size = ref.task_config(official, cli, args.task)

    def unavailable_policy(*_args, **_kwargs):
        raise RuntimeError("The expert-only selector attempted to invoke a policy")

    adapter = sys.modules[ref.POLICY_MODULE]
    adapter.eval = adapter.reset_model = unavailable_policy

    class ExpertOnly(paired_env_class(ref)):
        def start_rollout(self):
            self.event("expert_accepted_for_pair", requested_seed=self.requested_seed, episode_index=len(self.completed))
            raise AcceptedScene()

        def play_once(self):
            try:
                return super().play_once()
            except ref.ExpertInfrastructureError as error:
                cause = error.__cause__
                # The official evaluator advances the seed after this invalid planning scene.
                # Fail closed on other exceptions such as renderer, device or dependency errors.
                if isinstance(cause, (ValueError, AssertionError)) and str(cause) == "target_pose cannot be None for move action.":
                    self.rejected_reason = str(cause)
                    self.event("expert_invalid_scene", error_type=type(cause).__name__, message=str(cause))
                    raise cause
                raise

    env = ExpertOnly(official.class_decorator(args.task), official, journal, args.task, "expert-only", config)
    try:
        official.eval_policy(args.task, env, config, None, start, test_num=100,
                             video_size=video_size, instruction_type=cli.instruction_type)
    except AcceptedScene:
        state = ref.read_json(env.state_path)
        if state["candidate_seed"] != env.seed:
            raise RuntimeError("Expert acceptance and selection receipt disagree")
        report = {"task": args.task, "first_candidate": start, "accepted_candidate": env.seed,
                  "requested_seed": requested, "keep_prefix": len(prefix), "policy_calls": 0,
                  "reference_run_sha256": hash_file(args.reference_run / "run.json"),
                  "resume_relative_path": str(env.state_path.relative_to(root))}
        ref.atomic_json(root / "selection.json", report)
        print(json.dumps(report, indent=2))
    else:
        raise RuntimeError("The official expert never accepted a common scene")
    finally:
        env.cleanup()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    for name in ("reference-run", "output", "lingbot-root", "robotwin-root", "phase1-runner"):
        parser.add_argument("--" + name, required=True, type=lambda value: Path(value).resolve())
    parser.add_argument("--first-candidate", type=int)
    parser.add_argument("--keep-prefix", type=int, default=0)
    select_scene(parser.parse_args())


if __name__ == "__main__":
    main()
