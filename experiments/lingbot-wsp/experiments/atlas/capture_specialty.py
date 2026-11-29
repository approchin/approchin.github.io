#!/usr/bin/env python3
"""Record exact original-policy query tensors from a targeted randomized development replay."""

import argparse
from pathlib import Path
import sys

import numpy as np

import run_baseline as baseline


def install_capture(chunks, tag):
    release_loader = baseline.paired.load_phase1

    def load_phase1(path):
        reference = release_loader(path)
        original_chunk = reference.evaluate_chunk
        original_protocol = reference.run_protocol

        def run_protocol(cli):
            return {**original_protocol(cli), "specialty_diagnostic": tag,
                    "saved_query_indices": sorted(chunks),
                    "specialty_capture_sha256": baseline.paired.hash_file(Path(__file__))}

        def evaluate_chunk(env, connection, observation):
            if env.chunk_index not in chunks:
                return original_chunk(env, connection, observation)

            class CapturingClient:
                def infer(self, request):
                    response = connection.infer(request)
                    directory = env.directory / "observations"
                    directory.mkdir(exist_ok=True)
                    target = directory / f"chunk_{env.chunk_index:03d}.npz"
                    partial = target.with_suffix(".part")
                    with partial.open("wb") as stream:
                        np.savez_compressed(stream,
                            **{cam: request["observation.images." + cam] for cam in baseline.paired.CAMERAS},
                            state=request["observation.state"], action=response["action"], task=np.array(request["task"]),
                            actual_seed=env.seed, chunk_index=env.chunk_index, noise_seed=response["wsp_noise"]["seed"])
                    partial.replace(target)
                    return response

            return original_chunk(env, CapturingClient(), observation)

        reference.run_protocol = run_protocol
        reference.evaluate_chunk = evaluate_chunk
        return reference

    baseline.paired.load_phase1 = load_phase1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--diagnostic-tag", required=True)
    parser.add_argument("--diagnostic-run-seed", type=int, default=baseline.ATLAS_RUN_SEED)
    parser.add_argument("--capture-chunk", type=int, action="append")
    if any(flag in sys.argv[1:] for flag in ("--help", "-h")):
        parser.print_help()
        baseline.parse_args()
    options, remaining = parser.parse_known_args()
    chunks = set(options.capture_chunk or [0, 1, 2])
    if min(chunks) < 0 or not 0 <= options.diagnostic_run_seed <= 42948:
        parser.error("Invalid diagnostic seed or query index")
    sys.argv[1:] = remaining
    args = baseline.parse_args()
    args.seed = options.diagnostic_run_seed
    if args.output_dir.parent.name == "runs":
        raise ValueError("Use a dedicated development output outside the official atlas run directory")
    install_capture(chunks, options.diagnostic_tag)
    raise SystemExit(baseline.run_baseline(args))
