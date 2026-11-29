#!/usr/bin/env python3
"""Run a capped original-checkpoint specialty study request with actual Astra API."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import sys


def run(args):
    sys.path.insert(0, str(args.phase2.resolve()))
    import astra_edit as api

    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("The private runtime has no loaded project credential")
    request = {"model": api.MODEL, "input": json.loads(args.prompt.read_text()),
               "store": False, "reasoning": {"effort": args.effort}, "service_tier": "default",
               "max_output_tokens": args.output_tokens}
    prior = json.loads(args.prior.read_text())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    ledger_path = args.ledger or (args.output.parent / "budget.json")
    with ledger_path.with_suffix(".lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        if args.output.exists():
            raise FileExistsError(args.output)
        if args.ledger and not ledger_path.is_file():
            raise FileNotFoundError(ledger_path)
        budget = json.loads(ledger_path.read_text()) if ledger_path.exists() else {**prior, "new_requests": []}
        if args.ledger and any(item.get("purpose") == args.output.stem for item in budget["new_requests"]):
            raise RuntimeError("This request already has a reservation or settlement in the project ledger")
        counted = api.api_request(key, "/responses/input_tokens", {"model": api.MODEL, "input": request["input"]})
        tokens = int(counted["input_tokens"])
        if tokens > 20000:
            raise ValueError("The specialty prompt exceeds its bounded short-context setting")
        reserve = api.profile_cost({"input_tokens": tokens + 512, "output_tokens": args.output_tokens})
        total = budget["project_prior_upper_usd"] + sum(item.get("actual_upper_usd", item["reserved_usd"])
                                                      for item in budget["new_requests"])
        if not 0 < total + reserve <= min(49.0, budget["project_ceiling_usd"]):
            raise RuntimeError("The project credit guard would reject this request")
        entry = {"purpose": args.output.stem, "reserved_usd": reserve, "status": "reserved"}
        budget["new_requests"].append(entry)
        api.output_json(ledger_path, budget)
        print("Astra Responses request submitted for", args.output.stem, flush=True)
        response = api.api_request(key, "/responses", request)
        usage = response["usage"]
        entry.update(status="settled", actual_upper_usd=api.profile_cost(usage), response_id=response["id"])
        api.output_json(ledger_path, budget)
        answer = [item["text"] for message in response.get("output", []) if message.get("type") == "message"
                  for item in message.get("content", []) if item.get("type") == "output_text"]
        api.output_json(args.output, {"id": response["id"], "model": response["model"],
                                     "status": response["status"],
                                     "incomplete_details": response.get("incomplete_details"),
                                     "reasoning_effort": args.effort, "output": answer})
        print("Astra response received", response["status"], response["model"], flush=True)
    if not answer:
        raise RuntimeError("The response produced no executable research decision")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("phase2", "prompt", "prior", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, help="Use the existing project ledger across specialty tasks")
    parser.add_argument("--effort", choices=("max", "high", "medium"), default="max")
    parser.add_argument("--output-tokens", type=int, default=6000)
    args = parser.parse_args()
    if not 1 <= args.output_tokens <= 24000:
        parser.error("Invalid output limit")
    run(args)
