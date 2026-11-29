#!/usr/bin/env python3
"""Select saved development observations by measured task events and replay their original flow noise."""

import argparse
from dataclasses import dataclass
import importlib.util
import json
import math
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

import task_probe_signals as signals


PHASE2 = Path(__file__).resolve().parents[1] / "phase2"
FROZEN_REPLAY_SHA = "089b7f662465e680926e1eb38a129a791d76d8343ba092e05f0210ac04dd7e8d"
sys.path.insert(0, str(PHASE2))
from paired_eval import PAIR_PROTOCOL, SOURCE_SHA, derived_seed, hash_file


def frozen_replay():
    path = PHASE2 / "replay_probe.py"
    if hash_file(path) != FROZEN_REPLAY_SHA:
        raise ValueError(f"Unexpected Phase 2 replay source at {path}")
    spec = importlib.util.spec_from_file_location("_wsp_task_replay_frozen", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@dataclass
class Frame:
    path: Path
    episode: dict
    query: dict

    @property
    def key(self):
        return self.episode["actual_seed"], self.query["chunk_index"]

    @property
    def arm(self):
        # Hanging Mug has a left transfer and a right hang. Its official task metadata has no {a}.
        return "bimanual" if self.episode["task"] == "hanging_mug" else self.episode["scene_parameters"]["{a}"]

    @property
    def asset(self):
        return self.episode["scene_parameters"]["{A}"]


def read_cases(root, task, engine):
    protocol = engine.load_json(root / "run.json")["protocol"]
    arm, observer = protocol.get("arm", {}), protocol.get("task_probe_signals", {})
    if (protocol.get("split") != "dev" or protocol.get("run_seed") not in (0, 1)
            or protocol.get("lingbot_git") != engine.LINGBOT_REVISION or protocol.get("robotwin_git") != signals.ROBOTWIN_REV
            or (arm.get("variant"), arm.get("model_sha256"), arm.get("pair_protocol")) != ("original", SOURCE_SHA, PAIR_PROTOCOL)
            or not protocol.get("save_dev_observations") or task not in protocol.get("tasks", [])
            or task not in observer.get("tasks", []) or observer.get("schema") != signals.SCHEMA
            or observer.get("observer_sha256") != hash_file(Path(signals.__file__))
            or protocol["robotwin_file_sha256"].get(f"envs/{task}.py") != signals.TASK_HASHES[task]):
        raise ValueError("Expected an instrumented, saved, original-checkpoint development run for this task")
    cases = {}
    for path in sorted((root / task / "rollouts").glob("*/episode.json")):
        episode = engine.load_json(path)
        seed = episode["actual_seed"]
        if (episode["task"] != task or episode["setting"] != "demo_clean" or episode["instruction_type"] != "unseen"
                or episode["run_seed"] != protocol["run_seed"] or type(episode["official_success"]) is not bool
                or seed in cases or not episode["scene_parameters"].get("{A}")):
            raise ValueError(f"Invalid committed development episode in {path}")
        if task == "open_microwave" and episode["scene_parameters"].get("{a}") != "left":
            raise ValueError(f"Unexpected microwave arm in {path}")
        actions, frames = [], {}
        with (path.parent / "trajectory.jsonl").open() as stream:
            for line in stream:
                row = json.loads(line)
                if row["event"] == "executed_action":
                    if row["timestep"] != len(actions):
                        raise ValueError(f"Noncontiguous actions in {path}")
                    actions.append(row)
                elif row["event"] == "paired_query":
                    c, noise = row["chunk_index"], row["noise"]
                    snapshot = f"observations/chunk_{c:03d}.npz"
                    if (c in frames or row.get("saved_observation") != snapshot or row["timestep"] != c * engine.ACTION_STEPS
                            or noise.get("seed") != derived_seed("flow", task, seed, c)
                            or noise.get("shape") != [1, 50, 75] or noise.get("dtype") != "torch.bfloat16"
                            or not re.fullmatch(r"[0-9a-f]{64}", str(noise.get("sha256")))
                            or not (path.parent / snapshot).is_file()):
                        raise ValueError(f"Malformed saved observation for {seed}:{c}")
                    frames[c] = Frame(path.parent / snapshot, episode, row)
        if (len(actions) != episode["timesteps"] or not actions or len(frames) != math.ceil(len(actions) / engine.ACTION_STEPS)
                or actions[-1]["official_eval_success"] != episode["official_success"]
                or not frames or sorted(frames) != list(range(episode["policy_queries"]))):
            raise ValueError(f"Truncated trajectory in {path}")
        measures = signals.summarize(task, actions)
        if not measures or not measures["samples"]:
            raise ValueError(f"No action-end task geometry for committed episode {seed}")
        cases[seed] = {"frames": frames, "measures": measures}
    if not cases:
        raise ValueError(f"No committed {task} development observations at {root}")
    return cases


EVENTS = {
    "hanging_mug": ("right_first_open_after_closed_step", "first_rack_contact_step"),
    "open_microwave": ("first_reference_link_gripper_contact_step",),
}


def select(cases, task, picks):
    starts = [v["frames"][0] for v in cases.values()]
    successes = [s for s in starts if s.episode["official_success"]]
    failures = [s for s in starts if not s.episode["official_success"]]
    roles, comparisons, unavailable = {}, [], []

    def mark(frame, role):
        tags = roles.setdefault(frame.key, [])
        if role not in tags:
            tags.append(role)

    def anchor(frame, field):
        case = cases[frame.key[0]]
        t = case["measures"].get(field)
        if t is not None:
            return case["frames"][t // 50]

    def score(pair):
        a, b = pair
        common = sum(anchor(a, field) is not None and anchor(b, field) is not None for field in EVENTS[task])
        return (common == 0, a.asset != b.asset, -common, a.key, b.key)

    pairs = [(a, b) for a in successes for b in failures]
    chosen = list(min(pairs, key=score)) if pairs else [min(starts, key=lambda x: x.key)]
    if picks:
        if len(set(picks)) != len(picks) or len(picks) > 12:
            raise ValueError("Select up to 12 distinct SCENE:CHUNK observations")
        if any(s not in cases or c not in cases[s]["frames"] for s, c in picks):
            raise ValueError("Explicit pick is outside the selected development task")
        chosen = [cases[s]["frames"][0] for s in dict.fromkeys(s for s, _ in picks)]

    for start in chosen:
        fs = cases[start.key[0]]["frames"]
        mark(start, "entry")
        mark(fs[max(fs)], "last_query_before_official_success" if start.episode["official_success"] else "last_query_before_failure")
        for field in EVENTS[task]:
            frame = anchor(start, field)
            if frame is not None:
                mark(frame, "before_" + field)
                if start.key != frame.key:
                    comparisons.append(("within_scene_entry_to_" + field, start, frame))

    for success in [f for f in chosen if f.episode["official_success"]]:
        for failure in [f for f in chosen if not f.episode["official_success"]]:
            comparisons.append(("success_vs_failure_at_entry", success, failure))
            for field in EVENTS[task]:
                a, b = anchor(success, field), anchor(failure, field)
                if a is not None and b is not None:
                    comparisons.append(("success_vs_failure_before_" + field, a, b))
                else:
                    unavailable.append({"measure": field, "success_seed": success.key[0], "failure_seed": failure.key[0],
                                        "missing_in": [label for label, frame in (("success", a), ("failure", b)) if frame is None]})
            if task == "open_microwave":
                # Match at measured pre-action door progress beyond each scene's initial value.
                def opened(start):
                    fs = cases[start.key[0]]["frames"]
                    def fraction(f):
                        m = f.query.get("task_probe_signals", {})
                        return m.get("joint0_fraction_of_upper") if m.get("task") == task else None
                    initial = fraction(start)
                    return [(f, x) for f in fs.values() if initial is not None and (x := fraction(f)) is not None
                            and math.isfinite(x) and x > initial]

                a_frames, b_frames = opened(success), opened(failure)
                matches = []
                if a_frames and b_frames:
                    lower = max(min(x for _, x in a_frames), min(x for _, x in b_frames))
                    upper = min(max(x for _, x in a_frames), max(x for _, x in b_frames))
                    matches = [(abs(x-y), -min(x, y), a.key, b.key, a, b) for a, x in a_frames for b, y in b_frames
                               if lower <= x <= upper and lower <= y <= upper]
                    if matches:
                        _, _, _, _, a, b = min(matches, key=lambda item: item[:4])
                        mark(a, "matched_hinge_progress")
                        mark(b, "matched_hinge_progress")
                        comparisons.append(("success_vs_failure_at_matched_hinge_progress", a, b))
                if not matches:
                    unavailable.append({"measure": "matched_hinge_progress", "success_seed": success.key[0],
                                        "failure_seed": failure.key[0], "reason": "no overlapping sampled above-initial door progress"})

    if picks:
        selected = [cases[s]["frames"][c] for s, c in picks]
        for f in selected:
            mark(f, "explicit_selection")
    else:
        selected = [cases[s]["frames"][c] for s, c in sorted(roles)]
    keys = {f.key for f in selected}
    contrasts = [(name, a, b) for name, a, b in comparisons if a.key in keys and b.key in keys]
    def event_offsets(frame):
        t = frame.query["timestep"]
        measurements = cases[frame.key[0]]["measures"]
        return {field: measurements[field] - t for field in EVENTS[task]
                if measurements.get(field) is not None and t <= measurements[field] < t + 50}

    info = {
        "task": task, "available_successes": len(successes), "available_failures": len(failures),
        "selection": "explicit" if picks else "one success and one failure if available, preferring a shared measured event, then the same asset",
        "missing_outcomes": [x for x, group in (("success", successes), ("failure", failures)) if not group],
        "unavailable_event_matches": unavailable,
        "selected_cases": [{
            "seed": f.key[0], "asset": f.asset, "official_success": f.episode["official_success"],
            "measured_episode": cases[f.key[0]]["measures"],
        } for f in chosen],
        "frames": [{"scene_seed": f.key[0], "chunk_index": f.key[1], "roles": roles[f.key],
                    "measured_event_action_index_offset_within_chunk": event_offsets(f),
                    "query_geometry": f.query.get("task_probe_signals"), "query_error": f.query.get("task_probe_signals_error")}
                   for f in selected],
        "compared_frames": [{"contrast": name, "first": a.key, "second": b.key, "same_asset": a.asset == b.asset,
                             "same_instruction": a.episode["instruction"] == b.episode["instruction"]}
                            for name, a, b in contrasts],
        "comparison_basis": "Each snapshot has its own recorded images, state, instruction and flow noise. "
                            "Weight comparisons replay that snapshot exactly. Between-scene activation rankings "
                            "compare different trajectories at the reported sampled events.",
    }
    return selected, roles, contrasts, info


def run(args, engine, selected, roles, comparisons, info):
    output = args.output_dir.resolve()
    if output.exists() or output.is_symlink():
        raise ValueError(f"Probe output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    original_details = engine.record_details

    def details(frame, observation, actual, np_module):
        row = original_details(frame, observation, actual, np_module)
        if not row["saved_actions_exact"]:
            raise RuntimeError(f"Original fixed-noise actions differ from the saved policy output for {frame.key}")
        row.pop("gripper_at_query")
        state = observation[0]["observation.state"]
        row.update(task=args.task, phase=" / ".join(roles[frame.key]), event_roles=roles[frame.key],
                   grippers_at_query={"left": float(state[6]), "right": float(state[13])},
                   geometry_at_query=frame.query.get("task_probe_signals"))
        return row

    def rank(rows, arrays, top, np_module):
        index = {(r["scene_seed"], r["chunk_index"]): i for i, r in enumerate(rows)}
        offsets = {(f["scene_seed"], f["chunk_index"]): f["measured_event_action_index_offset_within_chunk"]
                   for f in info["frames"]}
        features = {name: values for name, values in arrays.items()
                    if name == "action_hidden" or name.startswith("swiglu_")}
        result = []
        for name, a, b in comparisons:
            for band, (start, stop) in enumerate(engine.ACTION_WINDOWS):
                band_features = {key: values[:, :, band:band + 1] for key, values in features.items()}
                item = engine.contrast(rows, band_features, [index[a.key]], [index[b.key]], name, top, np_module)
                item.update(
                    action_token_window=[start, stop], same_asset=a.asset == b.asset,
                    first_asset=a.asset, second_asset=b.asset,
                    first_events={event: offset for event, offset in offsets[a.key].items() if start <= offset < stop},
                    second_events={event: offset for event, offset in offsets[b.key].items() if start <= offset < stop},
                )
                result.append(item)
        return result

    # These substitutions affect this private module instance's recording
    # selection and report only. main, checkpoint checks, replay_once and every
    # Torch hook execute byte-for-byte from the original Phase 2 replay file.
    with TemporaryDirectory(prefix=".wsp-task-replay-", dir=output.parent) as work:
        stage = Path(work) / "probe"
        settings = argparse.Namespace(**{**vars(args), "output_dir": stage})
        engine.parse_args = lambda: settings
        engine.discover_recordings = lambda _root: selected
        engine.choose_recordings = lambda recording_list, _picks: recording_list
        engine.record_details = details
        engine.rank_contrasts = rank
        engine.main()
        summary = engine.load_json(stage / "summary.json")
        if not summary["all_original_actions_exact"] or not summary["first_case_hook_output_exact"]:
            raise RuntimeError("Original action replay or bare/hooked equivalence failed")
        summary.update(task=args.task, selection=info, frozen_phase2_replay_sha256=FROZEN_REPLAY_SHA,
                       observer_sha256=hash_file(Path(signals.__file__)),
                       task_replay_sha256=hash_file(Path(__file__)))
        (stage / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        stage.rename(output)


def main():
    engine = frozen_replay()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=tuple(EVENTS))
    parser.add_argument("--dev-run", type=Path, required=True)
    parser.add_argument("--plan-only", action="store_true", help="Print chosen frames and physical events without inference")
    for name in ("lingbot-root", "checkpoint-dir", "output-dir", "candidate-dir"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--pick", action="append", type=engine.pick_type)
    parser.add_argument("--layers", nargs="+", type=int, default=engine.DEFAULT_LAYERS)
    parser.add_argument("--top", type=int, default=5)
    args = parser.parse_args()
    if not args.plan_only and any(getattr(args, key) is None for key in ("lingbot_root", "checkpoint_dir", "output_dir")):
        parser.error("Inference requires --lingbot-root, --checkpoint-dir and --output-dir")
    if (not 1 <= args.top <= 20 or not 1 <= len(args.layers) <= 4 or len(set(args.layers)) != len(args.layers)
            or any(not 0 <= index < 36 for index in args.layers)):
        parser.error("Select one to four different expert layers in 0–35 and 1–20 top channels")
    cases = read_cases(args.dev_run.resolve(), args.task, engine)
    selected, roles, comparisons, info = select(cases, args.task, args.pick)
    if args.plan_only:
        print(json.dumps(info, indent=2, allow_nan=False))
        return
    run(args, engine, selected, roles, comparisons, info)


if __name__ == "__main__":
    main()
