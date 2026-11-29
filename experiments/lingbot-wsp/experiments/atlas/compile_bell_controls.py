#!/usr/bin/env python3
"""Create direction controls from the frozen, reversible bilateral Bell patch."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

import summarize as atlas
import write_bottle_q0_candidate as native


FROZEN = "3486b93bac37a735ed809cd3632202a7318a48ff54166b11d1eaae0c6a6bbd5b"
UNITS = {1648, 1906}
CONTROL_SEEDS = (13, 29, 47)


def read_patch(weights, base, treatment):
    from materialize_sparse_exploration import SCHEMA

    subject = atlas.read_object(treatment / "candidate_receipt.json")
    patch = treatment / "candidate_delta.npz"
    atlas.require(subject["schema"] == SCHEMA and subject["base_sha256"] == native.BASE
                  and subject["edited_sha256"] == FROZEN and native.digest(patch) == subject["patch_sha256"],
                  "Expected the frozen bilateral Bell sparse patch")
    _, plan_sha, plans, assets = weights.load_plan(treatment / "edit_plan.json", base)
    names = [native.MLP + f"{kind}_proj.weight" for kind in ("gate", "up", "down")]
    atlas.require(plan_sha == subject["plan_sha256"] and set(plans) == set(names) and not assets,
                  "Expected the three original Action Expert projections")
    planned = []
    for name in names:
        for edit in plans[name]:
            atlas.require(edit["op"] == "sparse_set", "A control requires exact edited endpoints")
            offsets = base.tensors[name].start + 4 * edit["positions"]
            planned.extend(zip(offsets.tolist(), edit["values"].view("<u4").tolist()))
    planned = np.asarray(sorted(planned), dtype=np.int64)
    with np.load(patch, allow_pickle=False) as sent:
        metadata = json.loads(sent["metadata"].tobytes())
        offsets, before, after = (sent[name] for name in ("offsets", "before", "after"))
    keys = ("schema", "base_sha256", "edited_sha256", "plan_sha256", "changed_words")
    atlas.require(all(metadata[key] == subject[key] for key in keys)
                  and offsets.shape == before.shape == after.shape == (4608,)
                  and offsets.dtype == np.dtype("<i8") and before.dtype == after.dtype == np.dtype("<u4")
                  and np.array_equal(planned, np.column_stack((offsets, after)))
                  and np.all(np.diff(offsets) > 0) and np.all((offsets - base.data_start) % 4 == 0),
                  "Patch words do not agree with the frozen plan")
    positions = (offsets - base.data_start) // 4
    words = np.memmap(base.model, mode="r", dtype="<u4", offset=base.data_start)
    atlas.require(np.array_equal(words[positions], before), "Source words differ from the verified original")
    return names, positions, before.view("<f4"), after.view("<f4"), subject


def summary(weights, old, proposed, changed):
    left, right, control = (values.astype(np.float64) for values in (old, proposed, changed))
    delta, actual = right - left, control - left
    base_bf, proposal_bf, control_bf = (weights.bf16_values(v).astype(np.float64) for v in (old, proposed, changed))
    return {"treatment_fp32_delta_l2":float(np.linalg.norm(delta)), "fp32_delta_l2":float(np.linalg.norm(actual)),
            "fp32_support":int(np.count_nonzero(actual)),
            "treatment_bf16_delta_l2":float(np.linalg.norm(proposal_bf-base_bf)),
            "treatment_bf16_support":int(np.count_nonzero(proposal_bf-base_bf)),
            "bf16_delta_l2":float(np.linalg.norm(control_bf-base_bf)),
            "bf16_support":int(np.count_nonzero(control_bf-base_bf))}


def prepare(args):
    weights, helpers = native.core(args.phase2_dir)
    base = weights.checkpoint(args.base_dir)
    names, positions, old, proposal, receipt = read_patch(weights, base, args.treatment_dir)
    random_edits = {seed:np.empty_like(old) for seed in CONTROL_SEEDS}
    rng = {seed:np.random.Generator(np.random.PCG64(seed)) for seed in CONTROL_SEEDS}
    reversed_edit = proposal.copy()
    for name in names:
        tensor = base.tensors[name]
        start, lo, hi = helpers.target_span(base, tensor, positions)
        flat = positions[lo:hi] - start
        down = name.endswith("down_proj.weight")
        unit = flat % tensor.shape[1] if down else flat // tensor.shape[1]
        atlas.require(set(unit.tolist()) == UNITS and hi-lo == 1536, "Unexpected Bell unit support")
        if down:
            reversed_edit[lo:hi] *= -1.
        for index in sorted(UNITS):
            words = np.flatnonzero(unit == index) + lo
            before = old[words]
            delta = proposal[words].astype(np.float64) - before
            norm = float(np.linalg.norm(delta))
            atlas.require(words.size == 768 and np.all(delta != 0.) and np.isfinite(norm),
                          "Expected all 768 numerical changes per projection and neuron")
            for seed, direction in rng.items():
                signs = direction.integers(0, 2, size=words.size, dtype=np.int8) * 2 - 1
                random_edits[seed][words] = helpers.match_f32_direction(before, signs, norm)[0]
    weights.require_same_file(base.model, base.identity)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    controls = {}
    for name, values in [(f"random_{seed}", v) for seed,v in random_edits.items()] + [("reverse_readout", reversed_edit)]:
        path = args.output_dir / f"{name}.json"
        plan = {"version":1,"base_sha256":native.BASE,"description":f"{name} control for {FROZEN}",
                "edits":helpers.sparse_edits(base, names, positions, values)}
        atlas.write_report(plan, path)
        controls[name] = {"plan_sha256":native.digest(path), **summary(weights,old,proposal,values)}
    manifest = {"schema":"wsp-bell-direction-controls-v1","candidate_sha256":FROZEN,
                "base_sha256":native.BASE,"treatment_patch_sha256":receipt["patch_sha256"],
                "random_design":"Fixed per-neuron per-projection FP32 support and L2, independent random signs",
                "reversed_design":"Exact polarity flip of the programmed down columns, gate and up identical",
                "ablations":"Use the original left-only and right-only candidates on the same panel",
                "controls":controls}
    atlas.write_report(manifest, args.output_dir / "controls.json")
    print(json.dumps(manifest), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", type=Path, required=True)
    parser.add_argument("--treatment-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--phase2-dir", type=Path, default=Path(__file__).resolve().parents[1]/"phase2")
    prepare(parser.parse_args())
