#!/usr/bin/env python3
"""Continue a completed Astra inspection round with one actual parameter edit."""

import argparse
import importlib.util
import json
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("editor", "base-dir", "evidence", "dev-report", "inspection", "run-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.editor.parent))
    spec = importlib.util.spec_from_file_location("astra_edit", args.editor)
    runtime = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runtime)

    preceding = json.loads((args.inspection / "api_usage.json").read_text())
    if all(call.get("conservative_cumulative_usd") is not None for call in preceding["calls"]):
        already = preceding["calls"][-1]["conservative_cumulative_usd"] if preceding["calls"] else 0
    else:
        raise ValueError("Review the outstanding request before continuing so it cannot be charged twice")
    remaining = 1.95 - already
    run = args.run_dir.resolve()
    run.mkdir(parents=True)
    base = runtime.weight_edit.checkpoint(args.base_dir)
    key = runtime.api_key()
    history = runtime.initial_context(args.evidence, {args.dev_report.name: args.dev_report})
    developer = {"role": "developer", "content": (
        "This call continues your prior inspection session. The experiment operator has asked you to "
        "commit one actual, small weight edit now. Do not request any more inspection calls. Read the "
        "attached simulator and fixed-frame evidence, choose a specific mechanism and call submit_edit "
        "with apply=true. Choose existing weights and pure arithmetic. The goal is a modest repair for "
        "the repeated right-arm hover. Identify uncertainty about the mechanism in the plan rationale. "
        "Keep the pre-contact approach and other arm intact to the extent the evidence supports. "
        "A real patch is a pilot, not a claim of higher success. Any referenced source vector must "
        "be an existing matrix row or column. Use a compact vector_add/scale/row_scale or sparse edit."
    )}
    inspection = []
    for path in sorted(args.inspection.glob("tool_*.json")):
        tool = json.loads(path.read_text())
        if tool["tool"] in {"find_tensors", "inspect_tensor"}:
            inspection.append(tool)
    facts = {"prior_tensor_inspections": inspection, "current_development_diagnostics": json.loads(args.dev_report.read_text())}
    history.extend([developer, {"role": "user", "content": json.dumps(facts, ensure_ascii=False)}])
    tools = [tool for tool in runtime.TOOLS if tool["name"] == "submit_edit"]
    request = {"model": runtime.MODEL, "input": history, "tools": tools,
               "parallel_tool_calls": False, "tool_choice": {"type": "function", "name": "submit_edit"}}
    tokens = runtime.api_request(key, "/responses/input_tokens", request)["input_tokens"]
    max_tokens = min(14000, int((remaining - (tokens + 512) * runtime.CACHE_WRITE_INPUT / 1e6)
                               * 1e6 / runtime.OUTPUT))
    if max_tokens < 2048:
        raise ValueError("There is insufficient remaining budget for a separate editor response")
    receipt = {"model": runtime.MODEL, "preceding_inspection": str(args.inspection), "status": "requested",
               "budget_usd": 1.95, "preceding_conservative_cost_usd": already,
               "reserved_usd": runtime.profile_cost({"input_tokens": tokens + 512, "output_tokens": max_tokens})}
    runtime.output_json(run / "finalize_api_usage.json", receipt)
    result = runtime.api_request(key, "/responses", {**request, "reasoning": {"effort": "max"}, "store": False,
                                 "max_output_tokens": max_tokens, "service_tier": "default"})
    usage = result["usage"]
    receipt.update(status=result["status"], model=result["model"], response_id=result["id"], usage=usage,
                   combined_conservative_cost_usd=already + runtime.profile_cost(usage))
    runtime.output_json(run / "finalize_api_usage.json", receipt)
    output = [item for item in result.get("output", []) if item.get("type") != "reasoning"]
    runtime.output_json(run / "response_apply.json", output)
    calls = [item for item in output if item.get("type") == "function_call"]
    if result["status"] != "completed" or len(calls) != 1 or calls[0]["name"] != "submit_edit":
        raise RuntimeError(f"Astra returned {result['status']} without one complete edit call")
    plan = json.loads(calls[0]["arguments"])
    if not plan.get("apply"):
        raise ValueError("The Astra output requested a preview only")
    recorded = runtime.dispatch("submit_edit", plan, base, {}, run, 1)
    runtime.output_json(run / "tool_apply.json", {"tool": "submit_edit", "result": recorded})
    print("Astra committed one real candidate:", recorded["committed"], flush=True)


if __name__ == "__main__":
    main()
