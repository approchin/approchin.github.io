#!/usr/bin/env python3
"""Partition the late-key pathway into state, common-action and later queries."""

import argparse
from pathlib import Path

import numpy as np

from alarmclock_observation_probe import TASK, assemble
from alarmclock_prefix_probe import PAIRS, run_branch
from alarmclock_query_probe import command_delta, selective_replay
from audit_capture import audit_development, replay
from measure_alarmclock import arms_from_urdf
from probe_phase import original_policy
from summarize import read_object, require, write_report


def run(args):
    import torch

    out, time_path = args.output.resolve(), args.timing.resolve()
    require(not out.exists(), "Choose a new context-probe output directory")
    original = read_object(time_path / "query_probe_result.json")
    require(original["original_sha256"] == replay.SOURCE_SHA and original["schema"] == "wsp-alarmclock-action-query-timing-v1",
            "Expected the byte-verified preceding timing experiment")
    draws = {(x["rise_seed"], x["comparator_seed"], x["noise_source"]): x for x in original["draws"]}
    require(set(draws) == {(r, c, n) for r, c in PAIRS for n in (0, 1)}, "Unexpected observed pair set")
    _, verified = audit_development(args.capture.resolve(), [TASK], 32)
    arms = arms_from_urdf(args.urdf)
    pairs = []
    for rise, comparator in PAIRS:
        records = [verified[(TASK, seed, 1)] for seed in (comparator, rise)]
        pairs.append((rise, comparator, records, [replay.load_observation(record, np) for record in records]))

    server, device, revision = original_policy(args.lingbot_root, args.checkpoint, torch)
    out.mkdir(parents=True)
    rows = []
    for rise, comparator, records, obs in pairs:
        for noise, noise_rec in enumerate(records):
            expected = draws[rise, comparator, noise]
            n = expected["common_executed_commands"]
            cross = time_path / expected["raw_archive"]
            require(replay.hash_file(cross) == expected["raw_sha256"], "Archived timing commands changed")
            inputs = assemble(obs, (1, 1, 1, noise))
            base, native_cache = run_branch(server, noise_rec, inputs, torch, device)
            _, donor = run_branch(server, noise_rec, assemble(obs, (0, 1, 1, noise)), torch, device)
            observed = tuple(range(1, n + 1))
            later = tuple(range(n + 1, replay.ACTION_STEPS + 1))
            groups = {"state_only": (0,), "common_executed_only": observed, "beyond_common_only": later,
                      "state_and_beyond": (0, *later)}
            sham = selective_replay(server, noise_rec, inputs, torch, device, native_cache, observed)
            full = selective_replay(server, noise_rec, inputs, torch, device, donor, None)
            with np.load(cross, allow_pickle=False) as raw:
                require(sham.tobytes() == base.tobytes() == raw["native"].tobytes()
                        and full.tobytes() == raw["all_queries"].tobytes(), "Original query controls did not reproduce")
            commands = {"native": base, "sham": sham, "all_queries": full}
            for name, indices in groups.items():
                commands[name] = selective_replay(server, noise_rec, inputs, torch, device, donor, indices)
            effects = {key: command_delta(arms, records[1].arm, n, base, change) for key, change in commands.items()}
            metric = "late_mean_signed_active_z_mm"
            remainder = effects["all_queries"][metric] - effects["common_executed_only"][metric] - effects["state_and_beyond"][metric]
            artifact = out / f"query_context_{rise}_{comparator}_{noise}.npz"
            with artifact.open("xb") as stream:
                np.savez_compressed(stream, **commands)
            rows.append({"rise_seed": rise, "comparator_seed": comparator, "noise_source": noise,
                         "arm": records[1].arm, "common_executed_commands": n, "query_groups": groups,
                         "timing_control_byte_exact": True, "late_z_nonadditivity_mm": remainder, "effects": effects,
                         "raw_archive": artifact.name, "raw_sha256": replay.hash_file(artifact)})
            print(f"Verified state/common/beyond partition {rise}/{comparator} draw {noise}", flush=True)
    write_report({"schema": "wsp-alarmclock-query-context-v1", "source_sha256": replay.SOURCE_SHA,
                  "lingbot_revision": revision, "semantics": "Beyond-common means outside the shared executed prefix of the pair.",
                  "draws": rows}, out / "query_context_probe_result.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "timing", "urdf", "lingbot-root", "checkpoint", "output"):
        ap.add_argument(f"--{name}", type=Path, required=True)
    run(ap.parse_args())
