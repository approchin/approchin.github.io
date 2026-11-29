#!/usr/bin/env python3
"""Check fixed-input isolation on the official chunked policy server.

Two samples retain the historical check and receipt. Three distinct development
samples exercise isolated connections, every pair, and every three-client order.
Four samples exercise four isolated references and cyclic and reversed orders
with four connections open. Each width has its own expiring permit.
"""

import argparse
import contextlib
from datetime import datetime, timedelta, timezone
import hashlib
from itertools import combinations, permutations
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


WSP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WSP / "phase2"))
import paired_eval as paired


SOURCE = paired.SOURCE_SHA
CAMERAS = paired.CAMERAS
THREE_SCHEMA = "wsp-policy-interleave-3-v1"
THREE_RECEIPT = "policy_interleave_3.json"
FOUR_SCHEMA = "wsp-policy-interleave-4-v1"
FOUR_RECEIPT = "policy_interleave_4.json"
PROOF_SCHEMAS = {3: THREE_SCHEMA, 4: FOUR_SCHEMA}
PROOF_RECEIPTS = {3: THREE_RECEIPT, 4: FOUR_RECEIPT}
POLICY_PORT = 8040
MAX_AGE = timedelta(hours=1)
CLIENTS = ("a", "b", "c")
PROOF_CLIENTS = {3: CLIENTS, 4: (*CLIENTS, "d")}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def observation(path):
    import numpy as np

    with np.load(path, allow_pickle=False) as raw:
        result = {f"observation.images.{name}": raw[name] for name in CAMERAS}
        result.update({"observation.state": raw["state"], "task": raw["task"].item(),
                       "wsp_noise_seed": int(raw["noise_seed"].item())})
    return result


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint(client, row):
    import numpy as np

    result = client.infer({key: value.copy() if isinstance(value, np.ndarray) else value for key, value in row.items()})
    return {"actions": digest(result["action"].tobytes()), "noise": result["wsp_noise"]}


def run_legacy_dual(args, WebsocketClientPolicy):
    one, two = args.sample
    if digest(one.read_bytes()) == digest(two.read_bytes()):
        raise ValueError("Use two different fixed development observations")
    left, right = observation(one), observation(two)
    client_a = WebsocketClientPolicy(host="127.0.0.1", port=args.port)
    client_b = WebsocketClientPolicy(host="127.0.0.1", port=args.port)
    try:
        metadata = client_a.get_server_metadata()
        if (client_b.get_server_metadata() != metadata or metadata.get("variant") != "original"
                or metadata.get("model_sha256") != SOURCE or metadata.get("policy_precision") != "bfloat16"):
            raise ValueError("The check requires the unedited release on both clients")
        answers = {}
        for name, client, sample in (("a", client_a, left), ("b", client_b, right)):
            client.reset("aloha-agilex")
            answers[name] = [fingerprint(client, sample)]
        answers["a"].append(fingerprint(client_a, left))
        client_a.reset("aloha-agilex")
        answers["b"].append(fingerprint(client_b, right))
        answers["a"].append(fingerprint(client_a, left))
    finally:
        client_a._ws.close()
        client_b._ws.close()
    all_equal = all(series[1:] == [series[0]] * (len(series) - 1) for series in answers.values())
    receipt = {"purpose": "engineering check only", "model_sha256": SOURCE, "gpu_uuid": metadata["gpu_uuid"],
               "all_equal": all_equal, "responses": answers,
               "fixed_development_observation_sha256": [digest(path.read_bytes()) for path in args.sample]}
    staged = args.output.with_suffix(".part")
    staged.write_text(json.dumps(receipt, indent=2) + "\n")
    staged.replace(args.output)
    print("Interleaved actions and initial noise match byte for byte:", all_equal, flush=True)
    return int(not all_equal)


def file_json_digest(value):
    return digest(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())


def is_sha256(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def normalize_uuid(value):
    return value.removeprefix("GPU-").lower()


def current_a100():
    text = subprocess.check_output(["nvidia-smi", "--query-gpu=name,uuid", "--format=csv,noheader"], text=True, timeout=10)
    lines = text.strip().splitlines()
    require(len(lines) == 1, "interleave proof requires one visible A100")
    name, uuid = (part.strip() for part in lines[0].split(",", 1))
    require("A100" in name and re.fullmatch(r"GPU-[0-9a-fA-F]{8}-(?:[0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12}", uuid),
            "interleave proof could not identify the A100")
    return {"name": name, "uuid": normalize_uuid(uuid)}


def loopback_sockets(port, state, proc=Path("/proc")):
    address = f"0100007F:{port:04X}"
    with (proc / "net/tcp").open() as stream:
        next(stream)
        return [fields[9] for line in stream if (fields := line.split())[1] == address and fields[3] == state]


def listener_identity(port, pid=None, proc=Path("/proc")):
    listeners = loopback_sockets(port, "0A", proc)
    require(len(listeners) == 1, "expected one exact IPv4 loopback policy listener")
    inode, = listeners
    socket = f"socket:[{inode}]"
    processes = [proc / str(pid)] if pid is not None else [p for p in proc.iterdir() if p.name.isdecimal()]
    owners = []
    for process in processes:
        for fd in (process / "fd").glob("*"):
            with contextlib.suppress(OSError):
                if os.readlink(fd) == socket:
                    owners.append(process)
                    break
    require(len(owners) == 1, "could not establish a unique owner for the loopback policy listener")
    owner, = owners
    fields = (owner / "stat").read_text().rsplit(")", 1)[1].split()
    require(fields[0] != "Z" and fields[19].isdigit(), "the policy listener process is no longer live")
    command = (owner / "cmdline").read_bytes()
    require(command, "the policy listener command is unavailable")
    return {"pid": int(owner.name), "start_ticks": int(fields[19]), "socket_inode": inode,
            "boot_id": (proc / "sys/kernel/random/boot_id").read_text().strip(),
            "net_namespace": os.readlink(proc / "self/ns/net"), "command_sha256": digest(command)}


def check_server_metadata(metadata, gpu, reference):
    identity = {**paired.artifact_identity("original", SOURCE), "policy_precision": "bfloat16",
                "lingbot_commit": reference.LINGBOT_REVISION}
    require(all(metadata.get(key) == value for key, value in identity.items()), "the service is not the pinned original paired policy")
    reported = metadata.get("gpu_uuid")
    require(isinstance(reported, str) and normalize_uuid(reported) == gpu["uuid"] and "A100" in metadata.get("gpu_name", ""),
            "live policy service reports a different GPU")
    return metadata


def load_client_type(lingbot_root):
    sys.path.insert(0, str(lingbot_root.resolve()))
    from deploy.websocket_client_policy import WebsocketClientPolicy

    return WebsocketClientPolicy


@contextlib.contextmanager
def client_session(client_type, port, reference):
    with reference.deadline(30, "fixed-input policy connection"):
        client = client_type(host="127.0.0.1", port=port)
    try:
        yield client
    finally:
        with contextlib.suppress(Exception):
            client._ws.close()


def proof_schedule(width=3):
    clients = PROOF_CLIENTS[width]
    for group_size in ((1, 2, 3) if width == 3 else (1, 4)):
        for group in combinations(clients, group_size):
            requests = [("reset", name) for name in group]
            if group_size == 1:
                name, = group
                requests += [("infer", name), ("infer", name), ("reset", name), ("infer", name)]
            else:
                orders = permutations(group) if width == 3 else (
                    order[i:] + order[:i] for order in (group, group[::-1]) for i in range(len(group)))
                for order in orders:
                    requests.extend(("infer", name) for name in order[:-1])
                    requests.append(("reset", order[0]))
                    requests.append(("infer", order[-1]))
                    requests.append(("infer", order[0]))
            yield list(group), [list(request) for request in requests]


def policy_input_digest(sample):
    arrays = {key: {"dtype": str(value.dtype), "shape": list(value.shape), "sha256": digest(value.tobytes())}
              for key, value in sample.items() if key.startswith("observation.")}
    return file_json_digest({"task": sample["task"], "arrays": arrays})


def checked_fingerprint(client, row):
    import numpy as np

    response = client.infer({key: value.copy() if isinstance(value, np.ndarray) else value for key, value in row.items()})
    action = np.asarray(response["action"])
    require(action.shape == (50, 14) and np.issubdtype(action.dtype, np.floating) and np.isfinite(action).all(),
            "fixed-input policy did not return a finite 50 by 14 action chunk")
    noise = response["wsp_noise"]
    result = {"actions": digest(action.tobytes()), "action_dtype": str(action.dtype), "action_shape": list(action.shape),
              "noise": {key: noise[key] for key in ("seed", "shape", "dtype", "sha256")}}
    check_fingerprint(result, row["wsp_noise_seed"])
    return result


def check_fingerprint(answer, seed):
    require(isinstance(answer, dict) and is_sha256(answer.get("actions")) and answer.get("action_shape") == [50, 14]
            and answer.get("action_dtype") in {"float16", "float32", "float64"}, "invalid action-byte digest evidence")
    noise = answer.get("noise", {})
    shape = noise.get("shape")
    require(isinstance(shape, list) and shape == [1, 50, 75] and all(type(item) is int for item in shape)
            and noise.get("dtype") == "torch.bfloat16" and type(noise.get("seed")) is int and noise["seed"] == seed
            and is_sha256(noise.get("sha256")), "invalid BF16 noise tensor digest evidence")


def assess_proof(receipt, width):
    samples = receipt["fixed_samples"]
    require(set(samples) == set(PROOF_CLIENTS[width]), "interleave receipt is missing distinct sample assignments")
    for field in ("archive_sha256", "policy_input_sha256"):
        hashes = [item.get(field) for item in samples.values()]
        require(all(is_sha256(value) for value in hashes) and len(set(hashes)) == width, "fixed observations must differ")
    seeds = [item.get("noise_seed") for item in samples.values()]
    require(all(type(seed) is int and 0 <= seed < 2**63 for seed in seeds) and len(set(seeds)) == width,
            "fixed observations must have distinct flow seeds")

    isolated = {}
    all_equal = True
    schedule = list(proof_schedule(width))
    rounds = receipt["rounds"]
    require(isinstance(rounds, list) and len(rounds) == len(schedule), "interleave proof is missing a required round")
    for (group, operations), actual in zip(schedule, rounds):
        require(actual["clients"] == group and actual["operations"] == operations,
                "interleave receipt omits a required isolation or mixed-client order")
        require(type(actual.get("established_connections")) is int and actual["established_connections"] == len(group),
                "the receipt lacks the expected number of live WebSocket connections")
        require(isinstance(actual["answers"], list) and len(actual["answers"]) == len(operations),
                "the receipt is missing a required reset or policy reply")
        for (operation, name), answer in zip(operations, actual["answers"]):
            if operation == "reset":
                require(answer is None, "the recorded reset sequence is inconsistent")
                continue
            check_fingerprint(answer, samples[name]["noise_seed"])
            if name not in isolated:
                require(len(group) == 1, "missing isolated reference reply")
                isolated[name] = answer
            all_equal &= answer == isolated[name]
    return all_equal


def assess_three(receipt):
    return assess_proof(receipt, 3)


def assess_four(receipt):
    return assess_proof(receipt, 4)


def atomic_receipt(path, receipt):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def prove_width(args, client_type, reference, width):
    names = PROOF_CLIENTS[width]
    require(len(args.sample) == width, "fixed sample count must equal the proof width")
    samples = {name: observation(path) for name, path in zip(names, args.sample)}
    proof_samples = {name: {"archive_sha256": digest(path.read_bytes()), "policy_input_sha256": policy_input_digest(samples[name]),
                            "noise_seed": samples[name]["wsp_noise_seed"]}
                     for name, path in zip(names, args.sample)}
    require(len({item["policy_input_sha256"] for item in proof_samples.values()}) == width
            and len({item["noise_seed"] for item in proof_samples.values()}) == width,
            "use distinct fixed development observations with distinct flow seeds")
    require(not loopback_sockets(args.port, "01"), "wait for existing policy clients to finish before the isolated proof")
    gpu = current_a100()
    listener = listener_identity(args.port)
    recorded = []
    first_metadata = None
    for group, operations in proof_schedule(width):
        with contextlib.ExitStack() as stack:
            clients = {name: stack.enter_context(client_session(client_type, args.port, reference)) for name in group}
            established = len(loopback_sockets(args.port, "01"))
            require(established == len(group), "unexpected policy connection count during proof")
            for client in clients.values():
                metadata = check_server_metadata(client.get_server_metadata(), gpu, reference)
                if first_metadata is None:
                    first_metadata = file_json_digest(metadata)
                require(file_json_digest(metadata) == first_metadata, "policy server identity changed during interleave proof")
            answers = []
            for operation, name in operations:
                with reference.deadline(30, "fixed-input policy request"):
                    if operation == "reset":
                        clients[name].reset("aloha-agilex")
                        answers.append(None)
                    else:
                        answers.append(checked_fingerprint(clients[name], samples[name]))
            recorded.append({"clients": group, "established_connections": established, "operations": operations, "answers": answers})
    require(listener_identity(args.port, listener["pid"]) == listener and current_a100() == gpu,
            "the live policy listener or A100 changed during the proof")
    completed = datetime.now(timezone.utc)
    receipt = {"schema": PROOF_SCHEMAS[width], "purpose": "engineering check only", "model_sha256": SOURCE,
               "gpu_uuid": gpu["uuid"], "gpu": gpu, "port": args.port, "listener": listener,
               "server_metadata_sha256": first_metadata, "fixed_samples": proof_samples, "rounds": recorded,
               "issued_utc": completed.isoformat(), "expires_utc": (completed + MAX_AGE).isoformat()}
    receipt["all_equal"] = assess_proof(receipt, width)
    receipt["verified_clients"] = width if receipt["all_equal"] else 0
    return receipt


def prove_three(args, client_type, reference):
    return prove_width(args, client_type, reference, 3)


def prove_four(args, client_type, reference):
    return prove_width(args, client_type, reference, 4)


def check_freshness(receipt, now=None):
    now = datetime.now(timezone.utc) if now is None else now
    issued = datetime.fromisoformat(receipt["issued_utc"])
    expires = datetime.fromisoformat(receipt["expires_utc"])
    require(issued.tzinfo is not None and expires.tzinfo is not None and timedelta(0) < expires - issued <= MAX_AGE
            and issued <= now < expires, "interleave proof has expired or has an invalid time interval")


def check_live_listener(receipt, port):
    check_freshness(receipt)
    require(receipt.get("port") == port and listener_identity(port, receipt["listener"]["pid"]) == receipt["listener"],
            "the listener process is no longer the one in the interleave proof")


def validate_width(receipt, lingbot_root, port, reference, width):
    require(receipt.get("schema") == PROOF_SCHEMAS[width] and receipt.get("model_sha256") == SOURCE
            and receipt.get("all_equal") is True and type(receipt.get("verified_clients")) is int
            and receipt["verified_clients"] == width, f"{width} workers require a verified {width}-client receipt")
    check_freshness(receipt)
    require(assess_proof(receipt, width), "recorded interleaved replies differ from an isolated reference")
    check_live_listener(receipt, port)
    gpu = current_a100()
    require(gpu == receipt.get("gpu") and gpu["uuid"] == receipt.get("gpu_uuid"), "interleave proof belongs to a different A100")
    require(not loopback_sockets(port, "01"), f"wait for existing policy clients to finish before admitting {width} workers")
    with client_session(load_client_type(lingbot_root), port, reference) as client:
        metadata = check_server_metadata(client.get_server_metadata(), gpu, reference)
        require(file_json_digest(metadata) == receipt.get("server_metadata_sha256"),
                "live server metadata differs from the interleave proof")
    check_live_listener(receipt, port)


def validate_three(receipt, lingbot_root, port, reference):
    validate_width(receipt, lingbot_root, port, reference, 3)


def validate_four(receipt, lingbot_root, port, reference):
    validate_width(receipt, lingbot_root, port, reference, 4)


def run(args):
    client_type = load_client_type(args.lingbot_root)
    width = len(args.sample)
    require(width in (2, 3, 4), "expected two, three or four fixed observations")
    widths = {"policy_interleave.json": 2, **{name: n for n, name in PROOF_RECEIPTS.items()}}
    require(widths.get(args.output.name, width) == width, "preserve the receipt for the other client width")
    if width == 2:
        return run_legacy_dual(args, client_type)
    reference = paired.load_phase1(WSP / "phase1/phase1_eval.py")
    lock = args.output.parent / "scheduler"
    lock.mkdir(exist_ok=True)
    with reference.run_lock(lock):
        atomic_receipt(args.output, {"schema": PROOF_SCHEMAS[width], "all_equal": False, "verified_clients": 0})
        receipt = prove_width(args, client_type, reference, width)
        atomic_receipt(args.output, receipt)
    print(f"{width}-client actions and BF16 noise match isolated references byte for byte:", receipt["all_equal"], flush=True)
    return int(not receipt["all_equal"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lingbot-root", type=Path, required=True)
    parser.add_argument("--sample", type=Path, nargs="+", required=True)
    parser.add_argument("--width", type=int, choices=(2, 3, 4), help="Verified client count; defaults to the sample count")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--port", type=int, default=POLICY_PORT)
    args = parser.parse_args()
    if len(args.sample) not in (2, 3, 4) or args.width not in (None, len(args.sample)) or not 1 <= args.port <= 65535:
        parser.error("Supply two, three or four fixed observations for the selected width and a valid loopback port")
    raise SystemExit(run(args))
