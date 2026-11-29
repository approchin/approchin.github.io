#!/usr/bin/env python3
"""Ask Astra to authorize a measured development-only write using a compact streamed tool call."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import urllib.error
import urllib.request

import numpy as np


MODEL = "gpt-6.2-astra"
DOWN = "model.qwenvl_with_expert.qwen_expert.model.layers.35.mlp.down_proj.weight"


def available_edit(work):
    probe = work / "probe"
    meta = json.loads((probe / "probe_manifest.json").read_text())
    if not meta["recordings"] or not all(x["action_replay_exact"] for x in meta["recordings"]):
        raise ValueError("Use real fixed-input activation evidence")
    signals = {}
    for row in meta["recordings"]:
        with np.load(probe / row["artifact"], allow_pickle=False) as traces:
            signals[(row["seed"], row["query"])] = traces["down_input"][:, :7]
    anchor = signals.pop((3200000, 2))
    target = np.sqrt(np.mean(np.square(anchor), axis=(0, 1)))
    controls = np.stack([np.sqrt(np.mean(np.square(y), axis=(0, 1))) for y in signals.values()]).max(0)
    consistent = np.abs(anchor.mean((0, 1))) >= 0.35 * target
    natural = np.flatnonzero(consistent & (target >= 0.01) & (target >= 2.5 * (controls + 0.001)))
    if len(natural):
        index = int(natural[np.argmax(target[natural] / (controls[natural] + 0.001))])
        mode = "natural_unit"
    else:
        model_path = work.parents[1] / "model/model.safetensors"
        from safetensors import safe_open

        with safe_open(str(model_path), framework="np") as weights:
            matrix = weights.get_tensor(DOWN)
        index = int(np.argmin(np.maximum(target, controls) * np.linalg.norm(matrix, axis=0)))
        mode = "written_gate_up_down"
    return {"mode": mode, "unit": index, "target_z_rms": float(target[index]),
            "protected_z_rms_max": float(controls[index]), "natural_eligible_units": len(natural),
            "protected_frame_count": len(signals)}


def atomic(path, data):
    part = path.with_suffix(".part")
    part.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    part.replace(path)


def select(work, effort, output_tokens, after_calibration):
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("The project key is unavailable in this runtime")
    choice = available_edit(work)
    kin = json.loads((work / "hammer_anchor_kinematics.json").read_text())
    evidence = {"failure": "held hammer approaches 57.6mm too far +X",
                "desired_right_joint_delta": kin["right_delta_q_rad"], "measured_last_mlp_candidate": choice,
                "matched_frames": 8, "goal": "authorize a reversible CPU edit using this measured unit and a signed down column"}
    if after_calibration:
        measured = json.loads((work / "probe/hammer_weight_probe_result.json").read_text())
        if measured["unit"] != choice["unit"]:
            raise ValueError("The finite-difference evidence belongs to a different write unit")
        results = {}
        for sign, values in measured["positive_and_reversed_replay"].items():
            target, = [x for x in values if (x["seed"], x["query"]) == (3200000, 2)]
            protected = [x for x in values if x is not target]
            results[sign] = {"target_world_shift_m": target["predicted_anchor_hammer_world_delta_m"],
                             "protected_max_first_seven_joint_delta_rad": max(x["max_first_seven_joint_delta_rad"] for x in protected),
                             "protected_max_full_chunk_joint_delta_rad": max(x["max_full_chunk_joint_delta_rad"] for x in protected)}
        evidence.update(calibration=results, first_seven_protection_tolerance_rad=0.035,
                        goal="authorize physical development replay only when the signed perturbation and early protection are supported")
    tool = {"type": "function", "name": "decide_hammer_write", "strict": True,
            "description": "Approve one bounded, original-based development edit or request one missing diagnostic.",
            "parameters": {"type": "object", "properties": {
                "decision": {"type": "string", "enum": ["materialize", "more_evidence"]},
                "unit": {"type": "integer", "enum": [choice["unit"]]},
                "method": {"type": "string", "enum": [choice["mode"]]},
                "reason": {"type": "string"}}, "required": ["decision", "unit", "method", "reason"],
                "additionalProperties": False}}
    request = {"model": MODEL, "store": False, "stream": True, "service_tier": "default",
               "max_output_tokens": output_tokens, "reasoning": {"effort": effort}, "tools": [tool],
               "tool_choice": {"type": "function", "name": tool["name"]}, "parallel_tool_calls": False,
               "input": [{"role": "developer", "content": (
                   "Give the function decision immediately. This is a single-scene exploratory direct action-expert "
                   "weight intervention: no gradients, no runtime rules, no final generalization claim. Mechanics, "
                   "probe records and local actuator basis are already verified. The solver will keep the same gate "
                   "for the reverse control and use one fixed-input linear calibration.")},
                   {"role": "user", "content": json.dumps(evidence)}]}
    body = json.dumps(request, separators=(",", ":")).encode()
    ledger = work / "budget.json"
    recipe = work / "astra_hammer_direct_recipe.json"
    with ledger.with_suffix(".lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        if recipe.is_file():
            print("A completed Astra recipe already exists", flush=True)
            return 0
        budget = json.loads(ledger.read_text())
        reserve = ((len(body) + 5120) * 10 + output_tokens * 40) / 1e6
        total = budget["project_prior_upper_usd"] + sum(r.get("actual_upper_usd", r["reserved_usd"])
                                                      for r in budget["new_requests"])
        if total + reserve > min(49.0, budget["project_ceiling_usd"]):
            raise RuntimeError("The project credit guard would reject this request")
        entry = {"purpose": "calibrated_hammer_write_decision" if after_calibration else "measured_hammer_write_decision", "reserved_usd": reserve,
                 "reasoning_effort": effort, "status": "reserved"}
        budget["new_requests"].append(entry)
        atomic(ledger, budget)
        atomic(work / "hammer_measured_gate_options.json", choice)
        req = urllib.request.Request("https://api.openai.com/v1/responses", data=body,
                                     headers={"Content-Type": "application/json", "Authorization": "Bearer " + key})
        print("Streaming actual Astra decision on observed activations", flush=True)
        result = None
        try:
            with urllib.request.urlopen(req, timeout=120) as response:
                for line in response:
                    if not line.startswith(b"data: "):
                        continue
                    message = line[6:].strip()
                    if message == b"[DONE]":
                        break
                    value = json.loads(message)
                    if value.get("type") in ("response.completed", "response.incomplete", "response.failed"):
                        result = value.get("response")
                        break
        except urllib.error.HTTPError as error:
            raise RuntimeError(f"The streamed Astra decision returned HTTP {error.code}") from None
        if not result:
            raise RuntimeError("No terminal streamed Astra response was recorded")
        usage = result.get("usage")
        if usage:
            entry.update(status="settled", actual_upper_usd=(usage["input_tokens"] * 10 + usage["output_tokens"] * 40) / 1e6,
                         response_id=result["id"])
            atomic(ledger, budget)
        items = [item for item in result.get("output", []) if item.get("type") == "function_call"]
        if result["status"] != "completed" or len(items) != 1 or items[0].get("name") != tool["name"]:
            atomic(work / f"measured_hammer_astra_unfinished_{effort}.json", {"id": result["id"], "status": result["status"],
                   "details": result.get("incomplete_details")})
            raise RuntimeError("Astra did not emit a completed write decision")
        answer = json.loads(items[0]["arguments"])
        if answer["unit"] != choice["unit"] or answer["method"] != choice["mode"]:
            raise ValueError("Astra selected a different unverified unit")
        record = {"id": result["id"], "model": result["model"], "status": result["status"], "reasoning_effort": effort,
                  "output": [json.dumps(answer)], "measured_option": choice, "decision": answer}
        target = recipe if answer["decision"] == "materialize" else (
            work / ("astra_hammer_calibrated_recipe_deferred.json" if after_calibration else "astra_hammer_recipe_deferred.json"))
        atomic(target, record)
        print("Actual Astra tool decision", answer["decision"], answer["method"], answer["unit"], flush=True)
    return int(answer["decision"] != "materialize")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--effort", choices=("max", "high", "medium"), default="max")
    parser.add_argument("--output-tokens", type=int, default=8192)
    parser.add_argument("--after-calibration", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.output_tokens <= 8192:
        parser.error("Choose a bounded output size")
    raise SystemExit(select(args.work.resolve(), args.effort, args.output_tokens, args.after_calibration))
