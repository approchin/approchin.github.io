#!/usr/bin/env python3
"""Decide whether to create an Astra WSP candidate from paired development evidence."""

import argparse
import fcntl
import json
import math
from pathlib import Path
import re
import subprocess
import sys


OFFICIAL_SHA = "12153da33b2712d1e17a35a334596f205bb95b6dcd6ad8725ef5d27d6d968752"


def development_evidence(paths, parent_sha):
    reports = {}
    for path in paths:
        raw = path.read_bytes()
        if len(raw) > 18000 or path.name in reports:
            raise ValueError("Development reports must be distinct and fit the local tool limit")
        doc = json.loads(raw)
        proof = doc.get("provenance", {})
        if doc.get("schema") != "wsp-development-feedback-v1" or proof.get("split") != "dev" \
                or proof.get("scenario_pairing_verified") is not True:
            raise ValueError(f"Unverified or non-development feedback: {path}")
        if parent_sha not in (proof["reference_weights_sha256"], proof["tested_weights_sha256"]):
            raise ValueError(f"Feedback does not cover the selected parent: {path}")
        reports[path.name] = (path, doc)
    return reports


def suite_evidence(path, parent_sha):
    from aggregate_shards import AGG_SCHEMA, DEFAULT_PLAN, catalog, read
    from paired_eval import CATALOG_SHA

    doc = read(path)
    allowed = catalog(DEFAULT_PLAN)
    verified, missing = set(doc["verified_tasks"]), set(doc["missing_tasks"])
    settings = doc["intended_protocol"]
    if (doc["schema"] != AGG_SCHEMA or doc["catalog_sha256"] != CATALOG_SHA
            or doc["status"] not in {"partial", "complete"} or doc["errors"] or doc["duplicate_tasks"]
            or settings["split"] != "dev" or settings["run_seed"] not in (0, 1)
            or doc["official_task_count"] != 50 or doc["verified_task_count"] != len(verified)
            or verified & missing or (verified | missing) != allowed or set(doc["per_task"]) != verified
            or (doc["status"] == "partial") != bool(missing)
            or parent_sha not in (doc["original_sha256"], doc["edited_sha256"])):
        raise ValueError("Use a verified official 50-task development report covering the parent checkpoint")
    rows = {}
    for task, row in doc["per_task"].items():
        if row["complete_and_matched"] is not True or row["mismatches"]:
            raise ValueError(f"The suite contains an unverified pair: {task}")
        rows[task] = {"pairs": row["paired_scene_count"], **row["paired_counts"]}
    return {"status": doc["status"], "verified_task_count": len(verified), "unmeasured_tasks": sorted(missing),
            "evaluation_purpose": settings["evaluation_purpose"], "original_sha256": doc["original_sha256"],
            "compared_sha256": doc["edited_sha256"], "paired_outcomes_by_task": rows}


def prompt_for(targets, parent_sha, reports, suite=None):
    developer = f"""You are the GPT-6.2 Astra weight editor in a completed RoboTwin loop.
The parent is the checkpoint with SHA-256 {parent_sha}. Your target tasks are {', '.join(targets)}.
Use the published diagnosis -> fixed-input probe -> sparse edit -> paired simulator outcome pattern.
Measured evidence is supplied for development seeds only. Reference success and regression cases explicitly.
Choose one justified candidate, which can include several coordinated tensor operations, or retain the parent.
For a proposed edit, explain the
phase, affected layers, arithmetic, predicted action or activation change, and the held-out falsifier
without seeing held-out data. Use existing observations and local tensor arithmetic. The model's action
head emits normalized flow velocities and is integrated before denormalization. A change of sign in the
flow is not itself a Cartesian direction. Consider other action families, positional phase selectivity,
and both arms when the evidence supports that distinction. Preserve successful approach/grasp phases.

The registered development report keys are {', '.join(reports)}. The complete report contents are
also present below. `submit_edit.plan_json` uses the exact top-level keys `version`, `base_sha256`,
`description`, and `edits`. `base_sha256` is the parent hash above.

No retraining, backpropagation, automated parameter search, replayed action injection, simulator or
scorer changes, or held-out reads. Inference uses exactly the official policy with the new weights.
Do not infer latent geometry from a single final success flag. You may use the tensor tools and apply
one sparse BF16-effective candidate. A submitted candidate must set apply=true and pin the parent SHA.
Put a concise rationale in the plan description and give a separate reason for each tensor operation.
The experimenter will validate it. Treat the development success rate as an observation, not a promise.
"""
    context = {name: doc for name, (_, doc) in reports.items()}
    if suite is not None:
        developer += """
The official task-suite development summary includes each verified task's paired outcomes and the missing tasks.
The target tasks supply positive evidence about mechanisms. Tasks with regressions, successful episodes and
unrelated mechanics supply evidence to protect. Look for a shared failure or a selective trigger before editing.
One paired scene is screening evidence. Treat empirical coverage and mechanism evidence separately. Predict what
will happen on non-target tasks, and specify what evidence would cause the evaluator to reject the candidate.
If the evidence cannot support a global candidate, call finish_without_edit and name the diagnostic that could.
"""
        context["official_task_suite"] = suite
    context = json.dumps(context, ensure_ascii=False)
    return [{"role": "developer", "content": developer}, {"role": "user", "content": context}]


def initialize_ledger(path, limit, previous):
    if path.is_file():
        ledger = json.loads(path.read_text())
        if ledger["project_ceiling_usd"] != limit or ledger["historical_upper_usd"] != previous:
            raise ValueError("The stored credit ceiling or prior usage differs from this invocation")
        return ledger
    return {"project_ceiling_usd": limit, "historical_upper_usd": previous, "requests": []}


def committed_or_reserved(ledger, run=None):
    total = ledger["historical_upper_usd"] if run is None else 0.0
    return total + sum(item.get("settled_upper_usd", item["reserved_usd"])
                       for item in ledger["requests"] if run is None or item["run"] == run)


def run_candidate(api, args, parent, reports, ledger, suite=None):
    history = prompt_for(args.target, args.parent_sha, reports, suite)
    finish = api.function("finish_without_edit", "Finish the round with the parent checkpoint intact.",
                          {"reason": {"type": "string"}, "next_observation": {"type": "string"}})
    tools = [*api.TOOLS, finish]
    final_tools = [tool for tool in tools if tool["name"] in {"submit_edit", finish["name"]}]
    diagnostics = {name: path for name, (path, _) in reports.items()}
    run = args.run_dir
    force_from = args.max_calls
    for turn in range(1, args.max_calls + 1):
        available = min(args.round_ceiling_usd - committed_or_reserved(ledger, run.name),
                        args.project_ceiling_usd - committed_or_reserved(ledger))
        # Retain room for a decision after read-only exploration.
        force = turn >= force_from or available < 1.25
        request = {"model": api.MODEL, "input": history,
                   "tools": final_tools if force else tools,
                   "parallel_tool_calls": False, "truncation": "disabled"}
        if force:
            history.append({"role": "developer", "content": "Conclude with one tool call. Use submit_edit with apply=true only for a justified edit, or finish_without_edit to retain the original weights."})
            request["tool_choice"] = "required"
        tokens = api.api_request(args.key, "/responses/input_tokens", request)["input_tokens"]
        if tokens > 160000:
            raise ValueError("The round exceeds the rate-checked context window")
        input_reserve = (tokens + 512) * api.CACHE_WRITE_INPUT / 1e6
        output_budget = available - input_reserve
        if not force:
            output_budget -= 0.65
        max_output = min(14000 if force else 8000, math.floor(output_budget * 1e6 / api.OUTPUT))
        if max_output < 2048:
            if force:
                break
            force_from = turn + 1
            continue
        reserve = api.profile_cost({"input_tokens": tokens + 512, "output_tokens": max_output})
        entry = {"run": run.name, "turn": turn, "status": "reserved", "reserved_usd": reserve,
                 "input_tokens_preflight": tokens, "max_output_tokens": max_output}
        ledger["requests"].append(entry)
        api.output_json(args.credit_ledger, ledger)
        result = api.api_request(args.key, "/responses", {**request, "store": False,
                 "include": ["reasoning.encrypted_content"], "max_output_tokens": max_output,
                 "reasoning": {"effort": "max"}, "service_tier": "default"})
        usage = result["usage"]
        entry.update(status=result["status"], response_id=result["id"], model=result["model"], usage=usage,
                     settled_upper_usd=api.profile_cost(usage))
        api.output_json(args.credit_ledger, ledger)
        api.output_json(run / "usage.json", [line for line in ledger["requests"] if line["run"] == run.name])
        output = result.get("output", [])
        api.output_json(run / f"response_{turn}.json", [item for item in output if item.get("type") != "reasoning"])
        if result["status"] != "completed":
            if force:
                break
            history.append({"role": "developer", "content": "The preceding response was incomplete. Keep the edit specification concise."})
            continue
        calls = [item for item in output if item.get("type") == "function_call"]
        if not calls:
            history.extend(output)
            history.append({"role": "developer", "content": "Use the registered tools to complete the diagnosis, then submit a justified edit or finish without changing the weight file."})
            continue
        history.extend(output)
        for item in calls:
            try:
                arguments = json.loads(item["arguments"])
                if item["name"] == finish["name"]:
                    reason = arguments["reason"].strip()
                    observation = arguments["next_observation"].strip()
                    if not reason or not observation:
                        raise ValueError("Provide the reason and the next discriminating observation")
                    api.output_json(run / "decision.json", {"status": "no_edit", "parent_sha256": args.parent_sha,
                                    "reason": reason, "next_observation": observation})
                    print(f"Parent retained after evidence review in {run}", flush=True)
                    return
                if item["name"] == "submit_edit":
                    plan = api.weight_edit.load_json(arguments["plan_json"])
                    if "base_sha256" not in plan and plan.get("parent_sha256") == args.parent_sha:
                        plan["base_sha256"] = plan.pop("parent_sha256")
                        arguments["plan_json"] = json.dumps(plan, allow_nan=False)
                        api.output_json(run / f"schema_normalization_{turn}.json",
                                        {"field": "parent_sha256", "canonical": "base_sha256", "value": args.parent_sha})
                returned = api.dispatch(item["name"], arguments, parent, diagnostics, run, turn)
            except (KeyError, ValueError, TypeError, OSError, subprocess.CalledProcessError) as error:
                returned = {"error": str(error)[:1000]}
            api.output_json(run / f"tool_{turn}.json", {"tool": item["name"], "result": returned})
            if returned.get("committed"):
                print(f"Candidate committed and verified in {run}", flush=True)
                return
            history.append({"type": "function_call_output", "call_id": item["call_id"], "output": json.dumps(returned)})
    raise RuntimeError("No final decision was recorded. Inspect the preserved responses and ledger before a new round.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("phase2-dir", "parent-dir", "run-dir", "credit-ledger"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--parent-sha", default=OFFICIAL_SHA)
    parser.add_argument("--target", action="append", required=True)
    parser.add_argument("--feedback", type=Path, action="append", required=True)
    parser.add_argument("--suite-report", type=Path, help="Verified official 50-task development aggregation")
    parser.add_argument("--historical-upper-usd", type=float, required=True)
    parser.add_argument("--project-ceiling-usd", type=float, default=49.0)
    parser.add_argument("--round-ceiling-usd", type=float, default=4.0)
    parser.add_argument("--max-calls", type=int, default=7)
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{64}", args.parent_sha) or not (0 <= args.historical_upper_usd < args.project_ceiling_usd <= 49) \
            or not (0 < args.round_ceiling_usd <= args.project_ceiling_usd and 1 <= args.max_calls <= 12):
        parser.error("Invalid checkpoint checksum, credit ceiling, or per-round limits")
    args.run_dir = args.run_dir.resolve()
    args.credit_ledger = args.credit_ledger.resolve()
    if args.run_dir.exists():
        raise ValueError("That round already has an output directory")
    reports = development_evidence(args.feedback, args.parent_sha)
    suite = suite_evidence(args.suite_report, args.parent_sha) if args.suite_report else None
    known_tasks = {task for _, doc in reports.values() for task in doc["tasks"]}
    if not set(args.target) <= known_tasks:
        raise ValueError("Every target must have measured paired development evidence")
    sys.path.insert(0, str(args.phase2_dir.resolve()))
    import astra_edit as api

    base = api.weight_edit.checkpoint(args.parent_dir)
    if api.weight_edit.file_info(base.model)["sha256"] != args.parent_sha:
        raise ValueError("Parent bytes do not match the requested provenance")
    api.BASE_SHA = args.parent_sha
    args.key = api.api_key()
    args.credit_ledger.parent.mkdir(parents=True, exist_ok=True)
    with Path("/tmp/lingbot-wsp-credit-serial.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ledger = initialize_ledger(args.credit_ledger, args.project_ceiling_usd, args.historical_upper_usd)
        args.run_dir.mkdir(parents=True)
        run_candidate(api, args, base, reports, ledger, suite)


if __name__ == "__main__":
    main()
