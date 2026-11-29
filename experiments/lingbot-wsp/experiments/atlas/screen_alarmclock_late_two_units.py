#!/usr/bin/env python3
"""Test if a second native SwiGLU unit can cancel earlier-phase activation."""

import argparse
import json
from pathlib import Path

import numpy as np

import screen_alarmclock_late_trigger as trigger
import write_bottle_q0_candidate as native
from summarize import require, write_report


def evaluate_units(cases, factors):
    return [np.stack([native.native_unit(r["x"], gate, up) for gate, up in factors], axis=-1) for r in cases]


def fit(cases):
    gate, up = trigger.fit(cases)
    approach = [r["mean"] for r in cases if r["query"] == 1 and r["role"] != trigger.TARGET]
    reference = np.stack(approach).mean(axis=0)
    require(reference @ reference > 0, "No observed earlier pressing context")
    factors = [(gate,up), (native.bf(-gate),native.bf(reference/(reference@reference)))]
    gram = np.zeros((2,2))
    rhs = np.zeros(2)
    n_target = sum(row["role"]==trigger.TARGET for row in cases)
    for case, activations in zip(cases,evaluate_units(cases,factors)):
        target = case["role"] == trigger.TARGET
        if target:
            activations = activations[:,:trigger.CORRECTION_TOKENS]
        x = activations.reshape(-1,2).astype(float)
        weight = 1/((n_target if target else len(cases)-n_target)*len(x))
        gram += weight*(x.T@x)
        if target:
            rhs += weight*x.sum(axis=0)
    ridge = float(np.linalg.eigvalsh(gram)[-1])*trigger.RELATIVE_RIDGE
    require(ridge > 0 and np.isfinite(ridge), "Degenerate two-unit design")
    return factors, np.linalg.solve(gram+ridge*np.eye(2),rhs)


def score(cases,factors,weights):
    observations = []
    for case, activations in zip(cases,evaluate_units(cases,factors)):
        signal = activations.astype(float)@weights
        early = signal[:,:trigger.CORRECTION_TOKENS]
        observations.append({"seed":case["seed"],"query":case["query"],"role":case["role"],
                             "early_mean":float(early.mean()),"early_rms":float(np.sqrt(np.mean(early**2))),
                             "peak_token_rms":float(np.sqrt(np.mean(signal**2,axis=0)).max())})
    targets = [r for r in observations if r["role"]==trigger.TARGET]
    guards = [r for r in observations if r["role"]!=trigger.TARGET]
    weakest = min(r["early_rms"] for r in targets)
    largest = max(r["peak_token_rms"] for r in guards)
    return {"target_to_protection_rms":weakest/max(largest,1e-12),
            "positive_target_directions":sum(row["early_mean"]>0 for row in targets),
            "query_measurements":observations}


def run(args):
    require(not args.output.exists(),"Choose a new two-unit screen result file")
    cases,_ = trigger.read_cases(args.probe,args.layer)
    cross_task = [c for c in cases if c["role"]=="cross_task_late_protection"]
    same_task = [c for c in cases if c["role"]!="cross_task_late_protection"]
    required_assets = sorted({c["asset"] for c in same_task if c["role"]==trigger.TARGET})
    folds = []
    for asset in required_assets:
        discovery = [c for c in same_task if c["asset"]!=asset]
        hold = [c for c in same_task if c["asset"]==asset]+cross_task
        factors, weights = fit(discovery)
        folds.append({"asset":asset,"coefficients":weights.tolist(), **score(hold,factors,weights)})
    report = {"schema":"wsp-late-hover-two-unit-development-screen-v1", "layer":args.layer,
              "probe_manifest_sha256":native.digest(args.probe/"probe_manifest.json"),"left_out_asset":folds,
              "scope":"Frozen original inputs, analytic two-coefficient cancellation. No action or checkpoint modified."}
    write_report(report,args.output)
    print(json.dumps({"layer":args.layer,"ratios":[f["target_to_protection_rms"] for f in folds]}),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--probe", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--layer", required=True, type=int, choices=range(36))
    run(p.parse_args())
