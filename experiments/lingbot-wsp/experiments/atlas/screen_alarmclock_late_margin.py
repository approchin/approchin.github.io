#!/usr/bin/env python3
"""Find a bias-free native SiLU sign margin on guarded hover observations."""

import argparse
from pathlib import Path

import numpy as np

import screen_alarmclock_late_trigger as trigger
import write_bottle_q0_candidate as native
from summarize import require, write_report


def fit(cases):
    targets = [r for r in cases if r["role"] == trigger.TARGET]
    guards = [r for r in cases if r["role"] != trigger.TARGET]
    require(targets and guards, "A signed gate needs target and protection contexts")
    anchors = [r["x"][:, :trigger.CORRECTION_TOKENS].mean((0, 1)) for r in targets]
    context = np.stack(anchors + [r["mean"] for r in guards])
    _, singular, right = np.linalg.svd(context, full_matrices=False)
    basis = right[singular > singular[0]*1e-6].T
    width = basis.shape[1]
    positive = np.concatenate([r["x"][:, :trigger.CORRECTION_TOKENS].reshape(-1, 768) @ basis for r in targets])
    negative = np.concatenate([r["x"].reshape(-1, 768) @ basis for r in guards])
    # Limit the largest basis coefficient. At inference the offset is zero and
    # only the ordinary MLP weight rows are used.
    signs = np.column_stack((np.concatenate((-positive, negative)), np.zeros(len(positive)+len(negative))))
    size = np.column_stack((np.concatenate((np.eye(width), -np.eye(width))), -np.ones(2*width)))
    from scipy.optimize import linprog

    result = linprog(np.r_[np.zeros(width), 1.], A_ub=np.vstack((signs,size)),
                     b_ub=np.r_[-np.ones(len(signs)), np.zeros(len(size))],
                     bounds=[(None,None)]*width+[(0,None)], method="highs", options={"time_limit":25})
    if not result.success:
        return None, {"separation_feasible":False,"solver_status":int(result.status),"solver_message":result.message,
                      "target_rows":len(positive),"protection_rows":len(negative),"basis_dimension":width}
    gate = basis @ result.x[:-1]
    # Calibrate the carrier on discovery geometry. This is a single algebraic
    # construction, followed by validation of the actual BF16 product.
    average = np.stack(anchors).mean(axis=0)
    hot = float(np.median(positive @ result.x[:-1]))
    require(hot > 0 and average @ average > 0, "Degenerate native target carrier")
    factors = native.bf(gate*(4/hot)), native.bf(average/(average @ average))
    return factors, {"separation_feasible":True,"target_rows":len(positive),"protection_rows":len(negative),
                     "basis_dimension":width,"l_inf_basis_norm":float(result.x[-1])}


def run(args):
    require(not args.output.exists(), "Use a new result path for the margin experiment")
    cases, _ = trigger.read_cases(args.probe)
    assets = sorted({r["asset"] for r in cases if r["role"] == trigger.TARGET})
    folds = []
    for asset in assets:
        discovery = [r for r in cases if r["asset"] != asset]
        hold = [r for r in cases if r["asset"] == asset]
        factors, info = fit(discovery)
        measured = trigger.score(hold, *factors) if factors else None
        folds.append({"left_out_asset":asset, **info, "held_development":measured})
    factors, info = fit(cases)
    report = {"schema":"wsp-native-late-query-sign-margin-v1", "scope":"Development, frozen original activations",
              "probe_manifest_sha256":native.digest(args.probe/"probe_manifest.json"),
              "input_projection":"Original query-mean span, no bias parameter, one deterministic LP per fold",
              "left_out_asset":folds, "full_fit":{**info,"measured":trigger.score(cases,*factors) if factors else None}}
    write_report(report,args.output)
    for row in folds:
        held = row["held_development"] or {}
        print(row["left_out_asset"],row["separation_feasible"],held.get("target_to_protection_rms"),flush=True)
    print("full_fit",info["separation_feasible"],flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--probe", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    run(p.parse_args())
