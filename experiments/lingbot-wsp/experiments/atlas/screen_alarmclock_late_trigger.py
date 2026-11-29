#!/usr/bin/env python3
"""Screen a native SwiGLU conjunction for recurrent left-arm alarm-clock hover."""

import argparse
import json
from pathlib import Path

import numpy as np

import write_bottle_q0_candidate as native
from summarize import read_object, require, write_report


TARGET = "left_hover_target"
OTHER_LATE = "right_arm_late_protection"
CORRECTION_TOKENS = 12
RELATIVE_RIDGE = 1e-3


def read_cases(probe, layer=35):
    manifest = read_object(probe / "probe_manifest.json")
    audit = read_object(probe / "input_audit.json")
    require(manifest["original_sha256"] == native.BASE and manifest["lingbot_git"] == native.REV
            and manifest["raw_action_token_count"] == 50 and manifest["raw_action_token_start"] == 0
            and layer in manifest["raw_layers"] and audit["schema"] == "wsp-late-query-development-replay-v1",
            "Expected original guarded full-chunk traces from the selected Action Expert layer")
    labels = {(r["task"], r["seed"], r["chunk"]):r["role"] for r in audit["queries"]}
    features, native_rms = [], []
    keys = manifest["raw_signal_keys"]
    suffix = "" if layer == 35 else f"_l{layer}"
    for row in manifest["recordings"]:
        key = row["task"],row["scene_seed"],row["chunk_index"]
        role = labels.pop(key)
        path = probe / row["activation_artifact"]
        require(row["saved_actions_exact"] and path.parent == probe and native.digest(path) == row["activation_sha256"],
                f"Unverified original gate input for {key}")
        with np.load(path, allow_pickle=False) as packet:
            x = packet[keys["gate_input"+suffix]].astype(float)
            down = packet[keys["down_input"+suffix]].astype(float)
            require(x.shape == (10, 50, 768) and down.shape == (10, 50, 2752)
                    and np.isfinite(x).all() and np.isfinite(down).all(), "Invalid raw SwiGLU trace")
            native_rms.append(np.sqrt(np.mean(down**2, axis=(0, 1))))
        flat = x.reshape(-1,x.shape[-1])
        rhs = x[:,:CORRECTION_TOKENS].sum(axis=(0,1)) / len(flat) if role == TARGET else np.zeros(x.shape[-1])
        features.append({"seed":key[1],"query":key[2],"asset":row["asset"],"role":role,"x":x,
                         "gram":flat.T @ flat / len(flat),"mean":flat.mean(axis=0),"up_rhs":rhs})
    require(not labels, "The replay is missing a frozen target or protection query")
    return features, np.max(native_rms, axis=0)


def fit(cases):
    groups = {label:[r for r in cases if r["role"] == label] for label in (TARGET, OTHER_LATE)}
    groups["early"] = [r for r in cases if r["role"] not in groups]
    require(all(groups.values()), "The trigger needs original target, early and late protection inputs")
    gram = sum(np.mean([r["gram"] for r in group], axis=0) for group in groups.values())
    phase = sum(sign * np.mean([r["mean"] for r in groups[name]], axis=0)
                for name, sign in ((TARGET,1), (OTHER_LATE,1), ("early",-1)))
    left_hover = np.mean([r["up_rhs"] for r in groups[TARGET]], axis=0)
    ridge = RELATIVE_RIDGE * float(np.linalg.eigvalsh(gram)[-1])
    require(np.isfinite(ridge) and ridge > 0, "No finite original gate-input covariance")
    vectors = np.linalg.solve(gram + ridge*np.eye(gram.shape[0]), np.stack((5*phase, left_hover), axis=1))
    return native.bf(vectors[:,0]), native.bf(vectors[:,1])


def score(cases, gate, up):
    rows = []
    for r in cases:
        signal = native.native_unit(r["x"], gate, up)
        token_rms = np.sqrt(np.mean(signal.astype(float)**2, axis=0))
        rows.append({"seed":r["seed"],"query":r["query"],"asset":r["asset"],"role":r["role"],
                     "early12_mean":float(signal[:,:CORRECTION_TOKENS].mean()),
                     "early12_rms":float(np.sqrt(np.mean(token_rms[:CORRECTION_TOKENS]**2))),
                     "max_token_rms":float(token_rms.max())})
    targets = [r for r in rows if r["role"] == TARGET]
    controls = [r for r in rows if r["role"] != TARGET]
    largest = max(r["max_token_rms"] for r in controls)
    smallest = min(r["early12_rms"] for r in targets)
    return {"target_queries":len(targets),"protection_queries":len(controls),"smallest_target_early12_rms":smallest,
            "largest_protection_token_rms":largest,"target_to_protection_rms":smallest/max(largest,1e-12),
            "positive_target_directions":sum(r["early12_mean"]>0 for r in targets),"queries":rows}


def quiet_units(checkpoint, phase2, activity, layer):
    weights,_ = native.core(phase2)
    base = weights.checkpoint(checkpoint)
    spec = base.tensors[f"{native.PREFIX}layers.{layer}.mlp.down_proj.weight"]
    require(spec.shape == (768,2752), "Unexpected original MLP weight layout")
    raw = np.memmap(base.model,dtype="<f4",mode="r",offset=spec.start,shape=spec.shape)
    contribution = activity*np.linalg.norm(native.bf(raw).astype(float),axis=0)
    ordered = np.argsort(contribution)
    return [{"unit":int(index),"native_activation_rms_max":float(activity[index]),
             "residual_rms_bound":float(contribution[index])} for index in ordered[:8]]


def run(args):
    require(not args.output.exists(), "Use a new output folder for a new trigger screen")
    cases, activity = read_cases(args.probe, args.layer)
    controls = [r for r in cases if r["role"] == "cross_task_late_protection"]
    discovery_cases = [r for r in cases if r["role"] != "cross_task_late_protection"]
    assets = sorted({r["asset"] for r in discovery_cases if r["role"] == TARGET})
    require(len(assets) == 2, "Both observed alarm-clock assets are required for the transfer screen")
    folds = []
    for asset in assets:
        discovery = [r for r in discovery_cases if r["asset"] != asset]
        evaluation = [r for r in discovery_cases if r["asset"] == asset] + controls
        gate, up = fit(discovery)
        folds.append({"left_out_asset":asset,**score(evaluation,gate,up)})
    gate, up = fit(discovery_cases)
    quiet = quiet_units(args.checkpoint,args.phase2_dir,activity,args.layer)
    args.output.mkdir(parents=True)
    np.savez_compressed(args.output/"proposed_input_rows.npz", gate=gate, up=up)
    report = {"schema":"wsp-late-hover-swiglu-development-screen-v1", "layer":args.layer,
              "probe_manifest_sha256":native.digest(args.probe/"probe_manifest.json"),
              "method":"Closed-form phase and left-hover projections evaluated together with native BF16 SiLU and multiplication",
              "relative_ridge":RELATIVE_RIDGE,"correction_tokens":CORRECTION_TOKENS,"left_out_asset":folds,
              "discovery_fit":score(discovery_cases,gate,up),"least_native_contribution_units":quiet}
    write_report(report,args.output/"trigger_screen.json")
    print(json.dumps({"folds":[{k:f[k] for k in ("left_out_asset","target_to_protection_rms","positive_target_directions","target_queries")} for f in folds],
                      "unit":quiet[0]}),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("probe","checkpoint","output"):
        p.add_argument(f"--{name}", required=True, type=Path)
    p.add_argument("--phase2-dir", type=Path, default=Path(__file__).resolve().parents[1]/"phase2")
    p.add_argument("--layer", type=int, default=35, choices=range(36))
    run(p.parse_args())
