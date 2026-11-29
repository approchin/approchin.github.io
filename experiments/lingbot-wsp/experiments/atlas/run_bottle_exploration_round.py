#!/usr/bin/env python3
"""Materialize a sparse plan, warm one candidate service and score six known scenes."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time


def stamp(label):
    print(datetime.now(timezone.utc).isoformat(), label, flush=True)


def connectable(port):
    with socket.socket() as client:
        client.settimeout(0.4)
        return client.connect_ex(("127.0.0.1", port)) == 0


def until(check, seconds, message):
    end = time.monotonic() + seconds
    while not check():
        if time.monotonic() >= end:
            raise TimeoutError(message)
        time.sleep(4)


def run(args):
    runtime = args.runtime_root.resolve()
    atlas = runtime / "failure_atlas"
    source = atlas / "worker_study_source"
    sim, vla = runtime / "sim/bin/python", runtime / "vla/bin/python"
    materializer = source / "phase2/materialize_sparse_exploration.py"
    pair_runner = args.pair_runner.resolve() if args.pair_runner else source / "atlas/run_bottle_v2_quick_pairs.py"
    preflight = pair_runner if args.pair_runner else pair_runner.with_name("run_bottle_edit_trial.py")
    sim_environment = ('set -eu; r=$1; if [[ -f "$r/graphics.env" ]]; then source "$r/graphics.env"; fi; '
                       'export XDG_RUNTIME_DIR="$r/xdg-runtime" PYTHONHASHSEED=0 OMP_NUM_THREADS=4; '
                       'export CUDA_HOME=/usr/local/cuda-12.8 PATH=/usr/local/cuda-12.8/bin:$PATH; '
                       'unset DISPLAY; shift; exec "$@"')
    sim_command = ["/bin/bash", "-c", sim_environment, "wsp-paired-round", str(runtime), str(sim)]
    extra = {}
    if args.panel_file:
        extra["--panel-file"] = str(args.panel_file.resolve())
    if args.same_device_original:
        extra["--same-device-original"] = str(args.same_device_original.resolve())
    if args.first_seed is not None:
        extra["--first-seed"] = str(args.first_seed)
    # Validate the simulator runner and forwarded options before writing or loading weights.
    help_text = subprocess.check_output([*sim_command, "-B", str(preflight), "--help"], text=True)
    if extra and preflight != pair_runner:
        help_text = subprocess.check_output([*sim_command, "-B", str(pair_runner), "--help"], text=True)
    missing = [flag for flag in extra if flag not in help_text.split()]
    if missing:
        raise ValueError(f"{pair_runner.name} does not accept {', '.join(missing)}")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    weights = args.reuse_weights.resolve() if args.reuse_weights else output / "weights"
    receipt_path = weights / "candidate_receipt.json"
    metadata = output / "server_start.json"
    marker = atlas / "bottle_weight_candidate_server.pid"
    if not receipt_path.is_file():
        if args.reuse_weights:
            raise ValueError("The checkpoint to reuse has no materialization receipt")
        stamp("single-pass sparse candidate write started")
        with (output / "materialization.log").open("xb") as log:
            subprocess.run([str(vla), "-u", str(materializer), "materialize", "--base-dir", str(runtime / "model"),
                            "--plan", str(args.plan), "--output-dir", str(weights)],
                           env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "2"},
                           check=True, stdout=log, stderr=subprocess.STDOUT)
        stamp("candidate checkpoint and reversible delta published")
    receipt = json.loads(receipt_path.read_text())
    if receipt["plan_sha256"] != hashlib.sha256(args.plan.read_bytes()).hexdigest():
        raise ValueError("The existing candidate belongs to a different edit plan")
    digest = receipt["edited_sha256"]
    if connectable(args.port):
        raise RuntimeError("Candidate port belongs to an existing listener")
    if marker.exists():
        pid = int(marker.read_text().strip())
        proc = Path("/proc") / str(pid) / "stat"
        if proc.exists() and proc.read_text().rsplit(")", 1)[1].split()[0] != "Z":
            raise RuntimeError("An existing candidate server still owns the shared runtime lane")
        marker.rename(output / f"prior_candidate_server_{pid}.pid")

    def memory_ready():
        free = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                                       text=True).strip()
        return int(free) >= 14000

    until(memory_ready, args.wait_seconds, "The current GPU has not freed enough policy memory")
    serve = source / "phase2/paired_eval.py"
    with (output / "server.log").open("ab") as log:
        server = subprocess.Popen(
            [str(vla), "-u", str(serve), "serve", "--variant", args.variant, "--expected-sha", digest,
             "--lingbot-root", str(runtime / "lingbot-vla"), "--checkpoint-dir", str(weights / "checkpoint"),
             "--port", str(args.port)],
            stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
            env={**os.environ, "QWEN25_PATH": str(runtime / "Qwen2.5-VL-3B-Instruct"),
                 "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "OMP_NUM_THREADS": "2"})
    trial = None
    try:
        with marker.open("x") as f:
            f.write(f"{server.pid}\n")
        metadata.write_text(json.dumps({"pid": server.pid, "variant": args.variant, "sha256": digest,
                                        "port": args.port}, indent=2) + "\n")

        stamp("candidate loading and six-scene lane reservation started")
        command = [*sim_command, "-u", str(pair_runner), "--runtime-root", str(runtime), "--variant", args.variant,
                   "--candidate-sha256", digest, "--candidate-receipt", str(receipt_path), "--port", str(args.port),
                   "--server-ready-timeout", "360", "--output-dir", str(output / "paired")]
        for flag, value in extra.items():
            command.extend((flag, value))
        trial = subprocess.Popen(command, start_new_session=True)
        while trial.poll() is None:
            if server.poll() is not None:
                raise RuntimeError("Candidate service exited; see server.log")
            time.sleep(2)
        if trial.returncode:
            raise subprocess.CalledProcessError(trial.returncode, trial.args)
        stamp("paired closed-loop screening completed")
    finally:
        if trial is not None and trial.poll() is None:
            try:
                os.killpg(trial.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                trial.wait(timeout=25)
            except subprocess.TimeoutExpired:
                os.killpg(trial.pid, signal.SIGKILL)
                trial.wait()
        if server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=25)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
        if marker.is_file() and marker.read_text().strip() == str(server.pid):
            marker.unlink()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runtime-root", required=True, type=Path)
    p.add_argument("--plan", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--variant", required=True)
    p.add_argument("--pair-runner", type=Path)
    p.add_argument("--panel-file", type=Path)
    p.add_argument("--same-device-original", type=Path)
    p.add_argument("--first-seed", type=int)
    p.add_argument("--reuse-weights", type=Path)
    p.add_argument("--port", type=int, default=8042)
    p.add_argument("--wait-seconds", type=int, default=1800)
    run(p.parse_args())
