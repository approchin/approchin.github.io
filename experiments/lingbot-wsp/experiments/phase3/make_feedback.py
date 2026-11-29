#!/usr/bin/env python3
"""Build an Astra-readable feedback snapshot from a matched RoboTwin development pair."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory


PAIR_EVAL = Path(__file__).resolve().parents[1] / "phase2" / "paired_eval.py"
OUTPUT_LIMIT = 18_000  # The read_development tool's current per-file byte limit.
ROBOT_TO_MODEL = (0, 1, 2, 3, 4, 5, 14, 6, 7, 8, 9, 10, 11, 15)
OUTCOMES = {(False, False): "both_fail", (False, True): "repaired",
            (True, False): "regressed", (True, True): "both_succeed"}
ARMS = {"left": tuple(range(7)), "right": tuple(range(7, 14))}
BELL_WINDOW = (0.025, 0.025, 0.03)
PROBED_TASKS = ("hanging_mug", "open_microwave")


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


@dataclass
class Case:
    seed: int
    episode: dict
    executed: list
    queries: dict

    @property
    def success(self):
        return self.episode["official_success"]


def dev_protocol(run):
    protocol = load_json(run / "run.json")["protocol"]
    if protocol.get("split") != "dev":
        raise ValueError("Only development artifacts may enter the editor feedback")
    if not load_json(run / "summary.json")["complete"]:
        raise ValueError(f"Incomplete development run: {run}")
    return protocol


def verified_comparison(base, edited):
    result = subprocess.run([sys.executable, str(PAIR_EVAL), "compare", str(base), str(edited)],
                            capture_output=True, text=True, check=False)
    try:
        report = json.loads(result.stdout)
    except ValueError as error:
        raise ValueError(f"Paired evaluator could not form a comparison. {result.stderr[-1500:]}") from error
    if result.returncode or not report.get("matched_exactly") or report["split"] != "dev":
        raise ValueError(f"Development trajectories are not comparable: {report.get('mismatches', [])}")
    return report


def read_cases(root, task):
    cases = {}
    for metadata in sorted((root / task / "rollouts").glob("*/episode.json")):
        episode = load_json(metadata)
        seed = episode["actual_seed"]
        if episode["task"] != task or seed in cases or type(episode["official_success"]) is not bool:
            raise ValueError(f"Invalid committed episode in {metadata}")
        trajectory = (root / episode["trajectory"]).resolve()
        if trajectory != (metadata.parent / "trajectory.jsonl").resolve():
            raise ValueError(f"Unexpected episode trajectory path in {metadata}")
        executed, queries = [], {}
        with trajectory.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                if row["event"] == "executed_action":
                    if any(len(row[name]) != 14 or not all(math.isfinite(x) for x in row[name])
                           for name in ("action", "actual_joint_state_after")):
                        raise ValueError(f"Invalid action or state in {trajectory}")
                    if row["timestep"] != len(executed):
                        raise ValueError(f"Non-contiguous executed actions in {trajectory}")
                    executed.append(row)
                elif row["event"] == "paired_query":
                    chunk = row["chunk_index"]
                    if chunk in queries:
                        raise ValueError(f"Duplicate paired query in {trajectory}")
                    queries[chunk] = row
        if (not executed or len(executed) != episode["timesteps"]
                or len(queries) != episode["policy_queries"]
                or executed[-1]["official_eval_success"] != episode["official_success"]):
            raise ValueError(f"Truncated or inconsistent rollout in {trajectory}")
        cases[seed] = Case(seed, episode, executed, queries)
    return cases


def rmed(values):
    values = [value for value in values if value is not None]
    return round(median(values), 5) if values else None


def arm_signature(case, columns):
    grip_col = columns[-1]
    measured = [row["actual_joint_state_after"] for row in case.executed]
    opening = [state[grip_col] for state in measured]
    first_close = next((i for i, value in enumerate(opening) if value < 0.2), None)
    reopen = None if first_close is None else next((
        i for i in range(first_close + 1, len(opening)) if opening[i] > 0.8
    ), None)
    terminal = measured[-50:]
    spread = [max(axis) - min(axis) for axis in zip(*(row[columns[0]:grip_col] for row in terminal))]
    return {
        "first_close_idx": first_close, "first_reopen_after_close_idx": reopen,
        "terminal_closed_fraction": round(sum(row[grip_col] < 0.2 for row in terminal) / len(terminal), 4),
        "terminal_max_joint_peak_to_peak_rad": round(max(spread), 5),
    }


def bell_signature(case):
    available = [(row["bell_geometry"], row["actual_joint_state_after"]) for row in case.executed
                 if "bell_geometry" in row]
    if not available:
        return None
    closed = [geo for geo, state in available if state[ARMS[geo["active_arm"]][-1]] < 0.2]
    distances = [geo["tcp_minus_bell_top_m"] for geo in closed]
    def normalized_distance(vector):
        return max(abs(value) / limit for value, limit in zip(vector, BELL_WINDOW))
    contacts = [geo["closest_contact_minus_bell_top_m"] for geo in closed
                if geo["closest_contact_minus_bell_top_m"] is not None]
    return {
        "post_action_samples": len(available), "sampled_closed_steps": len(closed),
        "closed_steps_with_contact": len(contacts),
        "closed_steps_with_contact_inside_window": sum(normalized_distance(v) < 1 for v in contacts),
        "min_closed_tcp_minus_top_z_m": round(min(v[2] for v in distances), 5) if distances else None,
        "last_50_closed_median_tcp_minus_top_xyz_m": [rmed(axis) for axis in zip(*distances[-50:])] if distances else None,
        "nearest_closed_contact_minus_top_xyz_m": [round(x, 5) for x in min(contacts, key=normalized_distance)] if contacts else None,
    }


def task_probe_signature(case):
    task = case.episode.get("task")
    if task not in PROBED_TASKS:
        return None
    query = case.queries.get(0, {}).get("task_probe_signals", {})
    terminal = next((row for row in reversed(case.executed)
                     if row.get("task_probe_signals", {}).get("task") == task), None)
    if not terminal and not query and not any("task_probe_signals_error" in row for row in case.executed):
        return None
    from task_probe_signals import summarize

    result = summarize(task, case.executed) or {"samples": 0, "measurement_errors": 0}
    result["samples_with_contact_data"] = result.get("samples_with_contact_data", 0)
    result["last_sample_idx"] = terminal["timestep"] if terminal else None
    if task == "hanging_mug":
        anchors = ("mug_minus_rack_midpoint_m", "mug_z_minus_0p86_m", "xy_inside_2cm_each_axis", "right_gripper_open")
        pivot = result.get("right_first_open_after_closed_step")
        sample_offsets = (-1, 0, 20)
        contact_columns = ("mug_contact_points",)
        if terminal and not result["post_open_samples_with_contact_data"]:
            for key in ("post_open_rack_contact_samples", "post_open_table_contact_samples",
                        "post_open_rack_contact_without_table_or_fingers_samples"):
                result[key] = None
    else:
        anchors = ("joint0_qpos", "joint0_fraction_of_upper", "joint0_success_threshold", "joint0_at_threshold")
        pivot = result.get("first_reference_link_gripper_contact_step")
        sample_offsets = (0, 20, 50)
        contact_columns = ("gripper_to_reference_link_contact_points", "left_tcp_to_reference_m", "left_gripper_closed")
    if pivot is not None:
        wanted = {pivot + offset for offset in sample_offsets}
        result["event_samples"] = {
            str(row["timestep"] - pivot): {key: sample[key] for key in anchors + contact_columns if key in sample}
            for row in case.executed if row["timestep"] in wanted
            and (sample := row.get("task_probe_signals", {})).get("task") == task
        }
    if query.get("task") == task:
        result["initial_query"] = {key: query[key] for key in anchors}
    if terminal:
        result["last_sample"] = {key: terminal["task_probe_signals"][key] for key in anchors if
                                 task != "hanging_mug" or key in ("xy_inside_2cm_each_axis", "right_gripper_open")}
    return result


def signatures(case):
    result = {side: arm_signature(case, columns) for side, columns in ARMS.items()}
    if geometry := bell_signature(case):
        result["bell"] = geometry
    if geometry := task_probe_signature(case):
        result["object_probe"] = geometry
    return result


def object_probe_coverage(stats):
    measurements = [row["object_probe"] for row in stats if "object_probe" in row]
    return {
        "episodes_with_samples": sum(row["samples"] > 0 for row in measurements),
        "episodes_with_contact_data": sum(row["samples_with_contact_data"] > 0 for row in measurements),
        "post_action_samples": sum(row["samples"] for row in measurements),
        "post_action_errors": sum(row["measurement_errors"] for row in measurements),
    }


def aggregate_failures(failures, task=None):
    arms = {}
    for side in ARMS:
        values = [record[side] for record in failures]
        arms[side] = {
            "n_closed": sum(row["first_close_idx"] is not None for row in values),
            "n_reopened": sum(row["first_reopen_after_close_idx"] is not None for row in values),
            "median_first_close_idx": rmed(row["first_close_idx"] for row in values),
            "median_reopen_idx": rmed(row["first_reopen_after_close_idx"] for row in values),
            "median_terminal_closed_fraction": rmed(row["terminal_closed_fraction"] for row in values),
            "median_terminal_max_joint_peak_to_peak_rad": rmed(row["terminal_max_joint_peak_to_peak_rad"] for row in values),
        }
    bell = [record["bell"] for record in failures if "bell" in record]
    if bell:
        arms["bell"] = {
            "n_episodes_with_geometry": len(bell),
            "n_with_sampled_closed_contact": sum(row["closed_steps_with_contact"] > 0 for row in bell),
            "n_with_sampled_closed_contact_inside_window": sum(row["closed_steps_with_contact_inside_window"] > 0 for row in bell),
            "median_min_closed_tcp_minus_top_z_m": rmed(row["min_closed_tcp_minus_top_z_m"] for row in bell),
        }
    measured = [row["object_probe"] for row in failures if row.get("object_probe", {}).get("samples", 0) > 0]
    if measured and task == "hanging_mug":
        post_open = [row for row in measured if row["post_open_samples_with_contact_data"] > 0]
        arms["object_probe"] = {
            "n_with_samples": len(measured), "n_with_post_open_contact_data": len(post_open),
            "n_with_post_open_rack_contact": sum(row["post_open_rack_contact_samples"] > 0 for row in post_open),
            "n_with_post_open_table_contact": sum(row["post_open_table_contact_samples"] > 0 for row in post_open),
            "median_peak_mug_function0_z_m": rmed(row["peak_mug_function0_z_m"] for row in measured),
        }
    if measured and task == "open_microwave":
        contacts = [row for row in measured if row["samples_with_contact_data"] > 0]
        arms["object_probe"] = {
            "n_with_samples": len(measured), "n_with_contact_data": len(contacts),
            "n_with_reference_link_gripper_contact": sum(row["first_reference_link_gripper_contact_step"] is not None for row in contacts),
            "median_peak_joint0_fraction_of_upper": rmed(row["peak_joint0_fraction_of_upper"] for row in measured),
            "median_last_joint0_qpos_minus_threshold": rmed(row["final_joint0_qpos_minus_threshold"] for row in measured),
        }
    return {"n_episodes": len(failures), **arms}


def action_phase(base, edited, start, stop):
    n = stop - start
    square, signed, physical_signed = [0.0] * 14, [0.0] * 14, [0.0] * 14
    for b, e in zip(base.executed[start:stop], edited.executed[start:stop]):
        for i, (original, patched) in enumerate(zip(b["action"], e["action"])):
            delta = patched - original
            square[i] += delta * delta
            signed[i] += delta
            physical_signed[i] += e["actual_joint_state_after"][i] - b["actual_joint_state_after"][i]
    top = [i for i in sorted(range(14), key=lambda i: -square[i])[:3] if square[i] > 0]
    return {
        "action_indices": [start, stop],
        "top_channels": [{"raw_index": i, "model_index": ROBOT_TO_MODEL[i],
                          "rms_target_delta": round(math.sqrt(square[i] / n), 6),
                          "mean_target_delta": round(signed[i] / n, 6),
                          "mean_post_action_state_delta": round(physical_signed[i] / n, 6)} for i in top],
    }


def example(base, edited, outcome, base_signature, edited_signature):
    shared = min(len(base.executed), len(edited.executed))
    phases = {"first_chunk_first_5": action_phase(base, edited, 0, min(5, shared))}
    if shared > 5:
        phases["first_chunk_remaining"] = action_phase(base, edited, 5, min(50, shared))
    if shared > 50:
        phases["closed_loop_after_first_chunk"] = action_phase(base, edited, 50, shared)
    active = base.episode["scene_parameters"].get("{a}")
    for side in (active,) if active in ARMS else ARMS:
        closes = (base_signature[side]["first_close_idx"], edited_signature[side]["first_close_idx"])
        if all(index is not None for index in closes) and (first := max(closes)) < shared:
            phases[f"first_50_at_or_after_both_{side}_closures"] = action_phase(base, edited, first, min(first + 50, shared))
    return {
        "scene_seed": base.seed, "label": outcome,
        "scene_parameters": base.episode["scene_parameters"],
        "steps": [len(base.executed), len(edited.executed)],
        "original": base_signature, "edited": edited_signature, "action_phase_deltas": phases,
    }


def rates(total, old, new):
    return {
        "paired_n": total, "original_successes": old, "edited_successes": new,
        "original_success_rate": round(old / total, 6), "edited_success_rate": round(new / total, 6),
        "delta_percentage_points": round(100 * (new - old) / total, 4),
        "relative_success_change": round((new - old) / old, 6) if old else None,
    }


def task_feedback(base, edited, examples, instrumented=False):
    if not base or base.keys() != edited.keys():
        raise ValueError("Task is missing paired committed scene seeds")
    task = next(iter(base.values())).episode.get("task")
    outcome_seeds = {label: [] for label in OUTCOMES.values()}
    base_stats = {seed: signatures(case) for seed, case in base.items()}
    edited_stats = {seed: signatures(case) for seed, case in edited.items()}
    for seed in sorted(base):
        outcome_seeds[OUTCOMES[base[seed].success, edited[seed].success]].append(seed)
    counts = {key: len(value) for key, value in outcome_seeds.items()}
    sample_outcomes = ("regressed", "repaired", "both_fail")
    def example_order(seed):
        coverage = sum(stats[seed].get("object_probe", {}).get("samples", 0) > 0 for stats in (base_stats, edited_stats))
        return -coverage, seed

    samples = [example(base[seed], edited[seed], label, base_stats[seed], edited_stats[seed])
               for label in sample_outcomes
               for seed in sorted(outcome_seeds[label], key=example_order)[:examples]]
    if instrumented and outcome_seeds["both_succeed"]:
        failed = outcome_seeds["both_fail"]
        failed_asset = base[failed[0]].episode["scene_parameters"].get("{A}") if failed else None
        seed = min(outcome_seeds["both_succeed"], key=lambda s: (
            base[s].episode["scene_parameters"].get("{A}") != failed_asset, example_order(s)))
        samples.append(example(base[seed], edited[seed], "both_succeed", base_stats[seed], edited_stats[seed]))

    result = {
        **rates(len(base), sum(case.success for case in base.values()), sum(case.success for case in edited.values())),
        "paired_counts": counts,
        "changed_outcome_dev_scenes": {label: outcome_seeds[label] for label in sample_outcomes[:2]},
        "failure_signatures": {
            "original": aggregate_failures([base_stats[seed] for seed in base if not base[seed].success], task),
            "edited": aggregate_failures([edited_stats[seed] for seed in edited if not edited[seed].success], task),
        },
        "examples": samples,
    }
    if instrumented or any("object_probe" in row for stats in (base_stats, edited_stats) for row in stats.values()):
        result["object_probe_coverage"] = {"original": object_probe_coverage(base_stats.values()),
                                           "edited": object_probe_coverage(edited_stats.values())}
    return result


def candidate_delta(summary, cases, original_sha, edited_sha):
    if (summary.get("protocol"), summary.get("original_sha256"), summary.get("candidate_sha256")) != (
        "wsp-dev-fixed-noise-probe-v1", original_sha, edited_sha,
    ) or not summary.get("all_original_actions_exact") or not summary.get("first_case_hook_output_exact"):
        raise ValueError("The fixed-input probe must match both checkpoints and exactly replay its original actions")
    task = summary.get("task", "click_bell")
    output = []
    for row in summary["observations"]:
        scene, chunk = row["scene_seed"], row["chunk_index"]
        if task not in cases or scene not in cases[task] or chunk not in cases[task][scene].queries:
            raise ValueError("A fixed-input probe row is outside the paired development run")
        query = cases[task][scene].queries[chunk]
        if (query["noise"]["sha256"] != row["initial_flow_noise_sha256"]
                or query["noise"]["seed"] != row["noise_seed"] or query["input_sha256"] != row["input_sha256"]):
            raise ValueError("A fixed-input probe row has different observation or noise provenance")
        delta = row["candidate_action_delta"]
        output.append({"scene_seed": scene, "chunk": chunk, "phase": row["phase"], "arm": row["arm"],
                       "candidate_minus_original": delta})
    result = {"task": task, "all_saved_original_actions_exact": True, "observations": output}
    if task in PROBED_TASKS:
        contrasts = [item for item in summary["contrasts"] if item["contrast"].startswith("success_vs_failure")
                     and (item.get("first_events") or item.get("second_events"))]
        result["phase_activation_contrasts"] = [{
            "contrast": item["contrast"], "scenes_and_chunks": [item["first"], item["second"]],
            "same_asset": item["same_asset"], "token_window": item["action_token_window"],
            "event_offsets": [item["first_events"], item["second_events"]],
            "top_channels": {key: [[x["index"], x["first_mean"], x["second_mean"], x["score"]] for x in ranking[:2]]
                             for key, ranking in item["top_channels"].items()},
        } for item in contrasts[:4]]
        result["activation_columns"] = ["channel", "success_mean", "failure_mean", "descriptive_score"]
    return result


def receipt_feedback(path, original_sha, edited_sha):
    receipt = load_json(path)
    if receipt["rollback"]["model_sha256"] != original_sha or receipt["output"]["files"]["model.safetensors"]["sha256"] != edited_sha:
        raise ValueError("Edit receipt hashes do not match this development pair")
    tensors = {}
    for name, data in receipt["tensor_diffs"].items():
        tensors[name] = {kind: {field: data[kind][field] for field in ("changed_values", "delta_l2")}
                         for kind in ("fp32", "bf16")}
    return {"plan_sha256": receipt["plan_sha256"], "tensors": tensors}


def probe_provenance(base, edited):
    declarations = {variant: protocol.get("task_probe_signals") for variant, protocol in (("original", base), ("edited", edited))}
    if not any(declarations.values()):
        return None
    from task_probe_signals import SCHEMA, SAMPLING, schema

    definition = schema()
    selected = set()
    for variant, metadata in declarations.items():
        if metadata:
            if metadata.get("schema") != SCHEMA or metadata.get("sampling") != SAMPLING:
                raise ValueError(f"Unsupported task-probe schema or sampling in {variant} development run")
            selected.update(metadata["tasks"])
    if not selected.issubset(definition["tasks"]):
        raise ValueError("Unsupported task-probe task")
    return {
        "schema": SCHEMA, "sampling": SAMPLING,
        "original_observer": declarations["original"], "edited_observer": declarations["edited"],
        "task_semantics": {task: definition[task] for task in sorted(selected)},
    }


def build(args):
    base_protocol = dev_protocol(args.original)
    edited_protocol = dev_protocol(args.edited)
    if base_protocol["tasks"] != edited_protocol["tasks"]:
        raise ValueError("Development task lists differ")
    compared = verified_comparison(args.original, args.edited)
    base_sha, edited_sha = compared["original_sha256"], compared["edited_sha256"]
    object_probes = probe_provenance(base_protocol, edited_protocol)
    tasks = {}
    selected_cases = {}
    for task in base_protocol["tasks"]:
        original = read_cases(args.original, task)
        edited = read_cases(args.edited, task)
        instrumented = object_probes is not None and task in object_probes["task_semantics"]
        result = task_feedback(original, edited, args.examples, instrumented)
        if details := compared.get("per_task", {}).get(task):
            if details["paired_counts"] != result["paired_counts"]:
                raise ValueError(f"Raw outcome counts disagree with the paired evaluator for {task}")
            result["exact_two_sided_mcnemar_p"] = details["exact_two_sided_mcnemar_p"]
        tasks[task] = result
        for case in original.values():
            case.executed.clear()
        selected_cases[task] = original
    totals = Counter()
    for task in tasks.values():
        totals.update(task["paired_counts"])
    before = totals["both_succeed"] + totals["regressed"]
    after = totals["both_succeed"] + totals["repaired"]
    n = sum(totals.values())
    if (n, before, after) != (compared["paired_scene_count"], compared["original_successes"], compared["edited_successes"]):
        raise ValueError("Raw success counts disagree with the paired evaluator")
    report = {
        "schema": "wsp-development-feedback-v1",
        "provenance": {"split": "dev", "reference_weights_sha256": base_sha, "tested_weights_sha256": edited_sha,
                       "lingbot_git": base_protocol["lingbot_git"], "robotwin_git": base_protocol["robotwin_git"],
                       "task_setting": base_protocol["task_setting"], "scenario_pairing_verified": True,
                       "evaluation_purpose": compared.get("evaluation_purpose"), "coverage": compared.get("coverage"),
                       "pairs_on_different_physical_gpu": compared.get("pairs_on_different_physical_gpu")},
        "micro": {**rates(n, before, after), "paired_counts": dict(totals),
                  "exact_two_sided_mcnemar_p": compared.get("exact_two_sided_mcnemar_p")},
        "macro_delta_percentage_points": round(sum(task["delta_percentage_points"] for task in tasks.values()) / len(tasks), 4),
        "tasks": tasks,
        "reading_notes": [
            "All examples are official development rollouts. Changes in success are paired by task and actual accepted scene seed.",
            "For examples, arrays and deltas compare original to edited. Action index ranges are zero-based half-open. The first chunk has identical input and initial noise. After its execution, policy observations can diverge.",
            "Target joints are raw radians and gripper values are unitless. The saved state contains measured arm qpos and the simulator's stored gripper control values. Terminal features use up to 50 final actions per episode.",
            "Geometry and contact features use post-action snapshots and can miss a contact during a physics substep. TCP position and fingertip clearance differ. Object probes report their latest sampled action index and contact-data counts. Null values indicate unavailable measurements or unobserved events. Compare contact counts with their sample denominators.",
        ],
        "iteration_request": "Use read-only development and tensor tools to choose the next single direct parameter edit independently from the reference checkpoint. Explain the failure signature and risk to preserved successes. Specify the tensor keys, slices, arithmetic, predicted fixed-input effects and a measurable closed-loop falsifier. Build one shared parameter perturbation evaluated by the existing policy and official success predicate. Keep all per-scene data in analysis. Score the edit in paired development runs before freezing it for held-out evaluation.",
        "method_reference": {"report": "Coelho and Solowjow, 2026", "url": "https://arxiv.org/abs/2611.31715",
                             "procedure": "Compare contact geometry and same-input action-expert response before choosing a candidate, then use paired closed-loop outcomes and an unseen validation set."},
    }
    if object_probes:
        report["object_probe_provenance"] = object_probes
    if args.probe_summary:
        report["fixed_input_replay"] = candidate_delta(load_json(args.probe_summary), selected_cases, base_sha, edited_sha)
    if args.edit_receipt:
        report["tested_parameter_edit"] = receipt_feedback(args.edit_receipt, base_sha, edited_sha)
    return report


def render(report):
    def encode():
        return (json.dumps(report, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode()
    data = encode()
    if len(data) <= OUTPUT_LIMIT:
        return data
    for task_name, task in report["tasks"].items():
        probe_rows = [row for row in task["examples"] if any("object_probe" in row[variant] for variant in ("original", "edited"))]
        columns = sorted({key for row in probe_rows for variant in ("original", "edited")
                          for key in row[variant].get("object_probe", {}) if key != "initial_query"})
        if columns:
            report.setdefault("compact_object_probe_example_columns", {})[task_name] = columns
        for row in probe_rows:
            first = row["original"].get("object_probe", {}).get("initial_query")
            second = row["edited"].get("object_probe", {}).get("initial_query")
            if first is not None and first == second:
                row["shared_initial_query_geometry"] = first
            for variant, initial in (("original", first), ("edited", second)):
                probe = row[variant].get("object_probe")
                row[variant] = {"object_probe": [probe.get(key) for key in columns] if probe else None}
                if initial is not None and first != second:
                    row[variant]["initial_query_geometry"] = initial
            windows = row["action_phase_deltas"]
            later = next((name for name in windows if name.endswith("closures")),
                         "closed_loop_after_first_chunk" if "closed_loop_after_first_chunk" in windows else "first_chunk_remaining")
            row["action_phase_deltas"] = {name: windows[name] for name in ("first_chunk_first_5", later) if name in windows}
            for phase in row["action_phase_deltas"].values():
                del phase["top_channels"][1:]
            report["object_probe_examples_compacted"] = True
    data = encode()
    if len(data) <= OUTPUT_LIMIT:
        return data
    flip_examples = {}
    for name, task in report["tasks"].items():
        for row in task["examples"]:
            if row["label"] in ("repaired", "regressed") and row["label"] not in flip_examples:
                flip_examples[row["label"]] = {"task": name, **row}
    # Keep every task and count. Drop persistent-failure examples before flips.
    for label in ("both_fail", "repaired", "regressed"):
        while len(data) > OUTPUT_LIMIT:
            existing = [(task, i) for task in report["tasks"].values()
                        for i, item in enumerate(task["examples"]) if item["label"] == label]
            if not existing:
                break
            task, i = max(existing, key=lambda entry: (
                not any("object_probe" in entry[0]["examples"][entry[1]][variant] for variant in ("original", "edited")),
                len(entry[0]["examples"]), entry[1],
            ))
            task["examples"].pop(i)
            report["examples_truncated_for_tool_limit"] = True
            data = encode()
    if len(data) > OUTPUT_LIMIT:
        compact_columns = ("n_closed", "n_reopened", "median_first_close_idx", "median_reopen_idx",
                           "median_terminal_closed_fraction", "median_terminal_max_joint_peak_to_peak_rad")
        report["compact_failure_arm_columns"] = compact_columns
        for task in report["tasks"].values():
            for result in task["failure_signatures"].values():
                for arm in ARMS:
                    result[arm] = [result[arm][key] for key in compact_columns]
        data = encode()
    if len(data) > OUTPUT_LIMIT:
        for task in report["tasks"].values():
            for kind, seeds in task["changed_outcome_dev_scenes"].items():
                task["changed_outcome_dev_scenes"][kind] = seeds[:6]
        report["sampled_flip_seed_limit_per_task_outcome"] = 6
        data = encode()
    if len(data) > OUTPUT_LIMIT:
        score_keys = ("paired_n", "original_successes", "edited_successes", "delta_percentage_points",
                      "relative_success_change")
        flip_keys = ("both_succeed", "repaired", "regressed", "both_fail")
        report["compact_task_score_columns"] = score_keys + flip_keys + ("exact_two_sided_mcnemar_p",)
        variants = ("original", "edited")
        report["compact_failure_variant_order"] = variants
        report["compact_failure_variant_columns"] = ("n_episodes", "left", "right", "geometry_if_present")
        report["compact_flip_seed_columns"] = ("repaired", "regressed")
        for task in report["tasks"].values():
            task["scores"] = [task.pop(key) for key in score_keys] + [task["paired_counts"][key] for key in flip_keys] + [
                task.pop("exact_two_sided_mcnemar_p", None),
            ]
            for key in ("paired_counts", "examples", "original_success_rate", "edited_success_rate"):
                task.pop(key)
            failure_variants = [task["failure_signatures"][variant] for variant in variants]
            geometry = [{key: row[key] for key in ("bell", "object_probe") if key in row} for row in failure_variants]
            task["failure_signatures"] = [[row["n_episodes"], row["left"], row["right"]] + ([geo] if geo else [])
                                           for row, geo in zip(failure_variants, geometry)]
            scenes = task.pop("changed_outcome_dev_scenes")
            task["sample_flip_scene_seeds"] = [scenes["repaired"], scenes["regressed"]]
        data = encode()
    if len(data) > OUTPUT_LIMIT:
        for task in report["tasks"].values():
            task["sample_flip_scene_seeds"] = [seeds[:2] for seeds in task["sample_flip_scene_seeds"]]
        report["sampled_flip_seed_limit_per_task_outcome"] = 2
        data = encode()
    if len(data) > OUTPUT_LIMIT:
        raise ValueError("Feedback exceeds the tool limit. The paired score and raw development artifacts remain available.")
    for label, row in flip_examples.items():
        if any(example["label"] == label for task in report["tasks"].values() for example in task.get("examples", [])):
            continue
        focus = report.setdefault("focus_examples", [])
        sample = {key: row[key] for key in ("task", "scene_seed", "label", "steps")}
        windows = row["action_phase_deltas"]
        second_window = "closed_loop_after_first_chunk" if "closed_loop_after_first_chunk" in windows else "first_chunk_remaining"
        sample["strongest_channel_per_action_window"] = {
            key: {"action_indices": value["action_indices"], "channel": value["top_channels"][0]}
            for key, value in windows.items() if key in ("first_chunk_first_5", second_window) and value["top_channels"]
        }
        focus.append(sample)
        candidate = encode()
        if len(candidate) <= OUTPUT_LIMIT:
            data = candidate
        else:
            focus.pop()
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "edited", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--probe-summary", type=Path, help="Exact same-input probe summary with the tested candidate")
    parser.add_argument("--edit-receipt", type=Path, help="Optional weight_edit.py receipt for the evaluated candidate")
    parser.add_argument("--examples", type=int, choices=range(1, 4), default=1, help="Maximum examples per task and outcome")
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        parser.error("The output already exists. Choose a new feedback path.")
    data = render(build(args))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".wsp-feedback-", dir=args.output.parent) as tmp:
        staged = Path(tmp) / "snapshot"
        staged.write_bytes(data)
        if args.output.exists() or args.output.is_symlink():
            raise FileExistsError(args.output)
        staged.rename(args.output)
    print(f"Wrote {len(data):,} bytes of paired development feedback to {args.output}")


if __name__ == "__main__":
    main()
