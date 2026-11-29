#!/usr/bin/env python3
"""Run the Astra weight editor against the pinned Colab CPU checkpoint."""

import argparse
import base64
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import urllib.error
import urllib.request

import weight_edit


MODEL = "gpt-6.2-astra"
BASE_SHA = "12153da33b2712d1e17a35a334596f205bb95b6dcd6ad8725ef5d27d6d968752"
API = "https://api.openai.com/v1"
STANDARD_INPUT = 8
CACHE_WRITE_INPUT = 10
OUTPUT = 40
MAX_OUTPUT_TOKENS = 8192
MAX_PARAMETERS = 65536
MAX_CALLS = 5

INSTRUCTIONS = f"""You are the editor for one development round of an actual LingBot-VLA
weight-space-programming experiment. Inspect the supplied simulation evidence and the pinned
model's local weights. Diagnose a falsifiable cause, propose a sparse parameter operation, and use
submit_edit to preview and materialize the candidate. You may choose any existing tensor. Prefer a
phase-specific mechanism with a prediction for successful or unrelated stages, where supported.
Distinguish observed contacts/poses from guesses made from camera images. Action-head values are
normalized flow velocities, not Cartesian commands. Ask for targeted diagnostics if needed.

Only immutable weights may differ between the A/B deployments. Do not train, optimize coefficients
against a dataset, backpropagate, add runtime logic, hardcode actions, change simulator or scoring,
or read held-out data. No arbitrary Python/network shell or file paths are accepted by the API tools.
The local tools apply tensor arithmetic and maintain the source provenance. All queries and results
are development only. Submit at most one candidate for this round, limited to {MAX_PARAMETERS}
changed scalars. Its base_sha256 must be {BASE_SHA}. If the evidence cannot justify a candidate,
state what read-only observation would discriminate the hypotheses rather than fabricating one."""


def function(name, description, properties):
    return {
        "type": "function", "name": name, "description": description, "strict": True,
        "parameters": {"type": "object", "properties": properties,
                       "required": list(properties), "additionalProperties": False},
    }


TOOLS = [
    function("find_tensors", "Find up to 32 checkpoint tensor names and shapes by substring.",
             {"contains": {"type": "string"}}),
    function("inspect_tensor", "Read tensor or row statistics and at most a short prefix of selected rows.",
             {"name": {"type": "string"}, "rows": {"type": "array", "items": {"type": "integer"}},
              "values_per_row": {"type": "integer"}}),
    function("read_development", "Read a registered compact development diagnostic, including activation summaries.",
             {"key": {"type": "string"}}),
    function("submit_edit", "Preview or apply a version 1 weight plan. Each edit has tensor, op and optional reason. "
             "Ops: scale (factor), row_scale (rows mapping index to factor), sparse_add or sparse_set "
             "(entries of index and value), add (inline delta array, optional scale), low_rank_add "
             "(inline left[m,r], right[r,n], optional scale). Also vector_add/vector_set on a matrix "
             "row or column (axis 0 or 1, position, vector). Its vector may be an inline array or "
             "a weighted combination of original rows/columns: {terms:[{tensor,axis,position,coefficient}], "
             "norm: optional target L2}. Set apply=false for a CPU preview and true to commit once.",
             {"plan_json": {"type": "string"}, "apply": {"type": "boolean"}}),
]


def output_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, allow_nan=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def api_key():
    if key := os.environ.get("OPENAI_API_KEY"):
        return key
    try:
        from google.colab import userdata
        key = userdata.get("OPENAI_API_KEY")
    except Exception as error:
        raise SystemExit(
            "OPENAI_API_KEY is unavailable in this Colab notebook. Grant access to its Colab Secret."
            f" ({type(error).__name__})"
        ) from None
    if not key:
        raise SystemExit("The Colab Secret OPENAI_API_KEY is empty.")
    return key


def api_request(key, path, payload=None):
    data = json.dumps(payload, allow_nan=False).encode() if payload is not None else None
    headers = {"Authorization": "Bearer " + key, "Content-Type": "application/json"}
    if project := os.environ.get("OPENAI_PROJECT_ID"):
        headers["OpenAI-Project"] = project
    request = urllib.request.Request(API + path, data=data, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=420) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        try:
            code = json.loads(error.read()).get("error", {}).get("code")
        except (UnicodeError, ValueError):
            code = None
        raise RuntimeError(f"OpenAI {path} returned HTTP {error.code}, code={code!r}") from None


def profile_cost(usage):
    # Budget at the 30-minute cache-write price on all input, even when cache usage is unknown.
    return (usage["input_tokens"] * CACHE_WRITE_INPUT + usage["output_tokens"] * OUTPUT) / 1e6


def initial_context(evidence, diagnostics):
    manifest = json.loads((evidence / "manifest.json").read_text())
    contents = []
    for name in [manifest["prompt"], *manifest["images"]]:
        if Path(name).name != name or name not in manifest["files"]:
            raise ValueError("Invalid development evidence name")
        content = (evidence / name).read_bytes()
        if hashlib.sha256(content).hexdigest() != manifest["files"][name]["sha256"]:
            raise ValueError(f"Evidence checksum mismatch for {name}")
        if name.endswith(".md") and len(content) <= 28000:
            contents.append({"type": "input_text", "text": content.decode()})
        elif name.endswith(".jpg") and len(content) <= 250000:
            encoded = base64.b64encode(content).decode("ascii")
            contents.append({"type": "input_image", "image_url": f"data:image/jpeg;base64,{encoded}", "detail": "high"})
        else:
            raise ValueError(f"Unexpected development evidence type or size: {name}")
    contents.append({"type": "input_text", "text": "Available new read-only dev diagnostics: " + ", ".join(diagnostics)})
    return [{"role": "developer", "content": INSTRUCTIONS}, {"role": "user", "content": contents}]


def read_vector(base, name, axis, position):
    tensor = base.tensors[name]
    if len(tensor.shape) != 2 or axis not in (0, 1) or not 0 <= position < tensor.shape[axis]:
        raise ValueError(f"Invalid matrix slice for {name}")
    mapped = weight_edit.np.memmap(base.model, dtype=weight_edit.F32, mode="r",
                                    offset=tensor.start, shape=tensor.shape)
    return weight_edit.np.array(mapped[position] if axis == 0 else mapped[:, position], dtype="float64")


def inline_edit(base, edit):
    if edit.get("op") not in ("vector_add", "vector_set"):
        if any(isinstance(edit.get(name), str) for name in ("delta", "left", "right")):
            raise ValueError("API plans must embed arrays or use matrix-slice arithmetic")
        return edit
    name, axis, position = edit["tensor"], edit["axis"], edit["position"]
    target = read_vector(base, name, axis, position)
    spec = edit["vector"]
    np = weight_edit.np
    if isinstance(spec, dict):
        if not 1 <= len(spec.get("terms", [])) <= 12:
            raise ValueError("Use at most 12 source vectors")
        values = np.zeros_like(target)
        for term in spec["terms"]:
            values += term["coefficient"] * read_vector(base, term["tensor"], term["axis"], term["position"])
        if (norm := spec.get("norm")) is not None:
            current = float(np.linalg.norm(values))
            if not math.isfinite(norm) or norm <= 0 or current == 0:
                raise ValueError("Requested vector norm must be positive for a nonzero vector")
            values *= norm / current
    else:
        values = np.asarray(spec, dtype="float64")
    if values.shape != target.shape or not np.isfinite(values).all():
        raise ValueError("Edit vector must be finite and match the selected row/column")
    entries = [{"index": [position, i] if axis == 0 else [i, position], "value": float(v)}
               for i, v in enumerate(values)]
    return {"tensor": name, "op": edit["op"].replace("vector", "sparse"),
            "reason": edit.get("reason", ""), "entries": entries}


def dispatch(name, args, base, diagnostics, run, turn):
    if name == "find_tensors":
        matches = [k for k in base.tensors if args["contains"] in k]
        return {"matches": len(matches), "tensors": {k: list(base.tensors[k].shape) for k in matches[:32]}}
    if name == "inspect_tensor":
        if len(args["rows"]) > 6 or not 0 <= args["values_per_row"] <= 32:
            raise ValueError("At most six rows and 32 values per row")
        query = argparse.Namespace(base_dir=base.directory, tensor=[args["name"]], stats=True,
                                   rows=args["rows"], values=False, sha256=False)
        result = weight_edit.inspect(query)["tensors"][args["name"]]
        if args["values_per_row"]:
            for row in args["rows"]:
                vector = read_vector(base, args["name"], 0, row)
                result["rows"][str(row)]["value_prefix"] = vector[:args["values_per_row"]].tolist()
        return result
    if name == "read_development":
        data = diagnostics[args["key"]].read_bytes()
        if len(data) > 18000:
            raise ValueError("Compact the development summary before requesting it")
        return {"data": data.decode()}
    if name != "submit_edit":
        raise ValueError(f"Unknown tool {name}")

    if (run / "candidate").exists():
        raise ValueError("This development round already committed a candidate")
    plan = weight_edit.load_json(args["plan_json"])
    if plan.get("base_sha256") != BASE_SHA or not 1 <= len(plan.get("edits", [])) <= 16:
        raise ValueError("Expected the pinned baseline checksum and 1–16 edit operations")
    output_json(run / f"astra_spec_{turn}.json", plan)
    plan["edits"] = [inline_edit(base, edit) for edit in plan["edits"]]
    path = run / f"plan_{turn}.json"
    output_json(path, plan)
    command = [sys.executable, str(Path(weight_edit.__file__)), "preview", "--base-dir", str(base.directory),
               "--plan", str(path)]
    preview = json.loads(subprocess.check_output(command, text=True))
    change = preview["totals"]
    if not 1 <= change["fp32"]["changed_values"] <= MAX_PARAMETERS or not change["bf16"]["changed_values"]:
        raise ValueError(f"Candidate fails the round's sparse, BF16-effective edit criterion: {change}")
    output_json(run / f"preview_{turn}.json", preview)
    if args["apply"]:
        command[2] = "apply"
        receipt = json.loads(subprocess.check_output([*command, "--output-dir", str(run / "candidate")], text=True))
        output_json(run / "candidate_receipt.json", receipt)
    return {"committed": args["apply"], "summary": change}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", type=Path)
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--dev-report", type=Path, action="append", default=[])
    parser.add_argument("--budget-usd", type=float, default=2.0)
    parser.add_argument("--verify-api", action="store_true")
    cli = parser.parse_args()
    access = api_key()
    if cli.verify_api:
        model = api_request(access, "/models/" + MODEL)
        print(json.dumps({"authenticated": True, "visible_model": model.get("id")}))
        return
    if not (cli.base_dir and cli.evidence and cli.run_dir and 0 < cli.budget_usd <= 2):
        parser.error("Editing requires base, evidence, run directory and a first-round budget of at most $2.")
    base = weight_edit.checkpoint(cli.base_dir)
    if weight_edit.file_info(base.model)["sha256"] != BASE_SHA:
        raise ValueError("The base checkpoint did not match the official release hash")
    diagnostics = {path.name: path for path in cli.dev_report}
    if len(diagnostics) != len(cli.dev_report):
        raise ValueError("Provide distinct development diagnostic basenames")
    run = cli.run_dir.resolve()
    run.mkdir(parents=True, exist_ok=True)
    with (run / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (run / "api_usage.json").exists():
            raise ValueError("This run already has a ledger; preserve it and review before another round")
        run_editor(access, cli, base, diagnostics, run)


def run_editor(key, cli, base, diagnostics, run):
    history = initial_context(cli.evidence, diagnostics)
    ledger = {"model": MODEL, "reasoning_effort": "max", "budget_usd": cli.budget_usd, "calls": []}
    guard_cost = 0.0
    for turn in range(1, MAX_CALLS + 1):
        request = {"model": MODEL, "input": history, "tools": TOOLS,
                   "parallel_tool_calls": False, "truncation": "disabled"}
        tokens = api_request(key, "/responses/input_tokens", request)["input_tokens"]
        reserve = profile_cost({"input_tokens": tokens + 512, "output_tokens": MAX_OUTPUT_TOKENS})
        if guard_cost + reserve > cli.budget_usd:
            print(f"Budget stopped before response {turn}; see {run / 'api_usage.json'}")
            break
        call = {"turn": turn, "preflight_input_tokens": tokens, "reserved_usd": reserve, "status": "requested"}
        ledger["calls"].append(call)
        output_json(run / "api_usage.json", ledger)
        result = api_request(key, "/responses", {**request, "store": False, "include": ["reasoning.encrypted_content"],
                             "max_output_tokens": MAX_OUTPUT_TOKENS, "reasoning": {"effort": "max"}})
        usage = result["usage"]
        guard_cost += profile_cost(usage)
        call.update(status=result["status"], response_id=result["id"], model=result["model"], usage=usage,
                    standard_price_usd=(usage["input_tokens"] * STANDARD_INPUT + usage["output_tokens"] * OUTPUT) / 1e6,
                    conservative_cumulative_usd=guard_cost)
        output_json(run / "api_usage.json", ledger)
        output = result.get("output", [])
        output_json(run / f"response_{turn}.json", [{k: v for k, v in item.items() if k != "encrypted_content"}
                                                    for item in output if item.get("type") != "reasoning"])
        print(f"Astra response {turn}: {result['status']}, {usage['input_tokens']} input, "
              f"{usage['output_tokens']} output, <= ${guard_cost:.4f} accumulated", flush=True)
        calls = [item for item in output if item.get("type") == "function_call"]
        if result["status"] != "completed" or not calls:
            break
        history.extend(output)
        for item in calls:
            try:
                returned = dispatch(item["name"], json.loads(item["arguments"]), base, diagnostics, run, turn)
            except (KeyError, ValueError, TypeError, OSError, subprocess.CalledProcessError) as error:
                returned = {"error": str(error)[:1000]}
            output_json(run / f"tool_{turn}.json", {"tool": item["name"], "result": returned})
            history.append({"type": "function_call_output", "call_id": item["call_id"], "output": json.dumps(returned)})
    print("Candidate committed:", (run / "candidate_receipt.json").is_file())


if __name__ == "__main__":
    main()
