#!/usr/bin/env python3
"""Compile a static readout that preserves V4 on repaired Q1 scenes and suppresses it on controls."""

import argparse
import io
import json
from pathlib import Path, PurePosixPath
import tarfile

import numpy as np

import compile_alarmclock_q1_readout as alarm


FAILED = tuple(f for f, _ in alarm.PAIRS)
NORMAL = tuple(n for _, n in alarm.PAIRS)
ROSTER = tuple(s for pair in alarm.PAIRS for s in pair)
HURT = (3300001, 3300032)
KEEP = 12
RIDGE = 1e-6
check = alarm.original.check


def full_capture(source):
    filenames = {(s, q): f"{alarm.TASK}_{s}_q{q}.npz" for s in ROSTER for q in (0, 1)}
    wanted = {*filenames.values(), "probe_manifest.json", "input_audit.json"}
    if source.is_dir():
        root = source
        if not (root / "probe_manifest.json").is_file():
            choices = [p.parent for p in source.glob("*/probe_manifest.json") if (p.parent / "input_audit.json").is_file()]
            check(len(choices) == 1, "Pass the full50 probe directory")
            root = choices[0]
        raw = {name: (root / name).read_bytes() for name in wanted}
    else:
        groups = {}
        with tarfile.open(source, "r|*") as archive:
            for member in archive:
                path = PurePosixPath(member.name)
                if member.isfile() and path.name in wanted:
                    group = groups.setdefault(path.parent, {})
                    check(path.name not in group, "Duplicate probe archive member")
                    group[path.name] = archive.extractfile(member).read()
        complete = [g for g in groups.values() if set(g) == wanted]
        check(len(complete) == 1, "Expected one full50 probe bundle for all six paired scenes")
        raw = complete[0]
    manifest, audit = (json.loads(raw[name]) for name in ("probe_manifest.json", "input_audit.json"))
    check(manifest["original_sha256"] == audit["base_sha256"] == alarm.original.BASE
          and audit["run_seed"] == 32 and manifest["lingbot_git"] == alarm.original.REV
          and (manifest["raw_action_token_start"], manifest["raw_action_token_stop_exclusive"]) == (0, 50)
          and manifest["raw_source_state_token_counts"]["readout_input"] == 0, "Wrong original full50 capture")
    verified = {(e["actual_seed"], q["chunk_index"]): q for e in audit["episodes"] if e["task"] == alarm.TASK
                for q in e["queries"]}
    records = {}
    for row in manifest["recordings"]:
        key = (row["scene_seed"], row["chunk_index"])
        if row["task"] == alarm.TASK and key in filenames:
            check(key not in records, "Duplicate scene-query record")
            records[key] = row
    check(records.keys() == filenames.keys(), "All six Q0 and Q1 records are required")
    cases = {}
    for key, row in records.items():
        seed, query = key
        proof, name = verified[key], filenames[key]
        check(row["arm"] == "left" and row["official_success"] == (seed in NORMAL)
              and row["timestep"] == proof["timestep"] == 50 * query and row["saved_actions_exact"]
              and row["activation_artifact"] == name and alarm.sha(raw[name]) == row["activation_sha256"]
              and row["input_sha256"] == proof["input_sha256"] and row["snapshot_sha256"] == proof["snapshot_sha256"]
              and row["initial_flow_noise_sha256"] == proof["noise_sha256"], "Native capture identity mismatch")
        with np.load(io.BytesIO(raw.pop(name)), allow_pickle=False) as trace:
            hidden = trace[manifest["raw_signal_keys"]["readout_input"]]
            action, noise = trace["action"], trace["initial_flow_noise_bytes"]
            check(hidden.shape == (10, 50, 768) and np.isfinite(hidden).all()
                  and action.shape == (50, 14) and action.dtype == np.float32 and np.isfinite(action).all()
                  and np.array_equal(trace["raw_action_token_indices"], np.arange(50))
                  and alarm.sha(action.tobytes()) == row["full_returned_action_f32_sha256"]
                  and noise.dtype == np.uint8 and noise.nbytes == 7500
                  and alarm.sha(noise.tobytes()) == proof["noise_sha256"], f"Native action/token/noise mismatch for {key}")
        cases[key] = (hidden.astype(np.float64), {
            "activation_sha256": row["activation_sha256"], "noise_sha256": proof["noise_sha256"],
            "action_f32_sha256": row["full_returned_action_f32_sha256"], "snapshot_sha256": proof["snapshot_sha256"],
            "executed_commands_original": proof["executed_commands"], "asset": row["asset"]})
    for failed, normal in alarm.PAIRS:
        check(cases[failed, 1][1]["asset"] == cases[normal, 1][1]["asset"], "Unmatched original asset")
    return cases, {f: alarm.sha(raw[f]) for f in ("probe_manifest.json", "input_audit.json")}


def original_rows(args):
    if args.checkpoint:
        return alarm.original.bf(alarm.read_head(args.checkpoint.resolve(), args.phase2_dir)).astype(float)
    check(alarm.original.digest(args.native_head_slice) == alarm.HEAD_SLICE, "Incorrect frozen original six-row slice")
    with np.load(args.native_head_slice, allow_pickle=False) as source:
        return source["out_weight"].astype(float)


def parent_change(plan_path, native):
    raw = plan_path.read_bytes()
    plan = json.loads(raw)
    check(plan["version"] == 1 and plan["base_sha256"] == alarm.original.BASE and len(plan["edits"]) == 1,
          "Expected the original-based V4 left readout plan")
    edit = plan["edits"][0]
    check(edit["tensor"] == alarm.HEAD and edit["op"] == "sparse_set", "Wrong V4 weight tensor or operation")
    actual = native.copy()
    seen = set()
    for entry in edit["entries"]:
        row, col = entry["index"]
        check(type(row) is int and type(col) is int and 0 <= row < 6 and 0 <= col < 768
              and (row, col) not in seen, "Unexpected or duplicate V4 coordinate")
        seen.add((row, col))
        actual[row, col] = entry["value"]
    delta = alarm.original.bf(actual).astype(float) - native
    check(np.isfinite(delta).all() and np.any(delta), "Empty or nonfinite V4 native BF16 change")
    stamp = {"v4_plan_sha256": alarm.sha(raw), "v4_effective_changed_words": int(np.count_nonzero(delta))}
    receipt = plan_path.parent / "checkpoint" / "weight_edit_receipt.json"
    if receipt.is_file():
        meta = alarm.original.read(receipt)
        check(meta["plan_sha256"] == stamp["v4_plan_sha256"]
              and meta["base"]["files"]["model.safetensors"]["sha256"] == alarm.original.BASE,
              "The sibling V4 checkpoint receipt disagrees with the edit plan")
        stamp["v4_checkpoint_sha256"] = meta["output"]["files"]["model.safetensors"]["sha256"]
    return delta, stamp


def covariance(cases, group):
    """Weighted query means. Euler calls and tokens do not increase a scene's total weight."""
    parts = []
    total = sum(weight for _, _, _, weight in group)
    for seed, query, tokens, weight in group:
        rows = cases[seed, query][0][:, :tokens].reshape(-1, 768)
        parts.append(rows * np.sqrt(weight / (total * len(rows))))
    matrix = np.concatenate(parts)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        gram = matrix.T @ matrix
    check(np.isfinite(gram).all(), "Nonfinite scene-balanced covariance")
    return gram


def bounded_projection(gram, rhs, native, limit):
    values, vectors = np.linalg.eigh((gram + gram.T) / 2)
    values = np.maximum(values, 0.)
    ridge = float(values[-1] * RIDGE)
    check(np.isfinite(ridge) and ridge > 0., "Degenerate full50 readout system")
    eig_rhs = np.einsum("oh,hk->ok", rhs, vectors, optimize=False)
    mu = 0.
    if np.linalg.norm(eig_rhs / (values + ridge)) > limit:
        lo, hi = 0., float(np.linalg.norm(eig_rhs) / limit)
        for _ in range(64):
            mid = (lo + hi) / 2
            if np.linalg.norm(eig_rhs / (values + ridge + mid)) > limit:
                lo = mid
            else:
                hi = mid
        mu = hi
    delta = np.einsum("oi,hi->oh", eig_rhs / (values + ridge + mu), vectors, optimize=False)
    # BF16 rounding is coordinatewise monotone with a scalar multiplier; enforce the same norm bound after rounding.
    def effective(gain):
        return alarm.original.bf(native + gain * delta).astype(float) - native
    gain = 1.
    if np.linalg.norm(effective(gain)) > limit:
        lo, hi = 0., 1.
        for _ in range(32):
            mid = (lo + hi) / 2
            if np.linalg.norm(effective(mid)) <= limit:
                lo = mid
            else:
                hi = mid
        gain = lo
    final = effective(gain)
    check(np.isfinite(final).all() and np.any(final) and np.linalg.norm(final) <= limit * (1+1e-12),
          "No nonzero, V4-norm-bounded BF16 correction")
    return final, {"ridge": ridge, "ridge_fraction": RIDGE, "norm_multiplier": mu,
                   "rounding_gain": gain, "v4_frobenius": float(limit), "new_frobenius": float(np.linalg.norm(final))}


def fit(cases, repairs, hurts, hurt_weight, v4_delta, native, repair_weight=1.):
    keep = repair_weight * covariance(cases, [(s, 1, KEEP, 1) for s in repairs])
    q0 = covariance(cases, [(s, 0, 50, hurt_weight if s in hurts else 1) for s in ROSTER])
    normals = covariance(cases, [(s, 1, 50, hurt_weight if s in hurts else 1) for s in NORMAL])
    rhs = np.einsum("oh,hk->ok", v4_delta, keep, optimize=False)
    return bounded_projection(keep + q0 + normals, rhs, native, np.linalg.norm(v4_delta))


def measurements(hidden, parent, result, start, end):
    view = hidden[:, start:end]
    old = np.einsum("eth,kh->etk", view, parent, optimize=False)
    new = np.einsum("eth,kh->etk", view, result, optimize=False)
    def rms(a):
        return float(np.sqrt(np.mean(a*a)))
    old_sum, new_sum = (alarm.original.DT * x.sum(axis=0) for x in (old, new))
    return {"token_half_open": [start, end], "v4_per_call_rms": rms(old), "new_per_call_rms": rms(new),
            "per_call_difference_from_v4_rms": rms(new-old),
            "v4_integrated_max_six_norm": float(np.linalg.norm(old_sum, axis=1).max()),
            "new_integrated_max_six_norm": float(np.linalg.norm(new_sum, axis=1).max()),
            "new_minus_v4_integrated_rms": rms(new_sum-old_sum)}


def run(args):
    output = args.output.resolve()
    for source in (args.probe, args.checkpoint, args.native_head_slice, args.v4_plan):
        if source is not None:
            p = source.resolve()
            check(output != p and not output.is_relative_to(p) and not p.is_relative_to(output), "Keep outputs separate")
    repairs = tuple(sorted(args.repair_seeds))
    hurts = tuple(sorted(args.hurt_seeds))
    check(repairs and len(set(repairs)) == len(repairs) and set(repairs) <= set(FAILED),
          "Use distinct caller-confirmed newly repaired original failures")
    check(len(set(hurts)) == len(hurts) and set(hurts) <= set(NORMAL),
          "Use distinct caller-confirmed regressions from the originally successful scenes")
    check(3. <= args.hurt_weight <= 8., "The registered hurt weight must be between 3 and 8 inclusive")
    check(np.isfinite(args.repair_weight) and args.repair_weight > 0., "Repair weight must be positive and finite")
    native = original_rows(args)
    parent, identity = parent_change(args.v4_plan, native)
    cases, hashes = full_capture(args.probe)
    delta, info = fit(cases, repairs, hurts, args.hurt_weight, parent, native, args.repair_weight)
    rows, cols = np.nonzero(delta)
    entries = [{"index": [int(i), int(j)], "value": float(native[i,j] + delta[i,j])} for i,j in zip(rows,cols)]
    plan = {"version": 1, "base_sha256": alarm.original.BASE, "description": "Static protected repair of the V4 alarm readout.",
            "edits": [{"tensor": alarm.HEAD, "op": "sparse_set", "entries": entries,
                       "reason": "Preserve V4's native-path readout on repaired Q1 prefixes and suppress it on full Q0 and normal Q1."}]}
    report = {}
    for (s, q), (h, evidence) in sorted(cases.items()):
        role = "repair" if q == 1 and s in repairs else "Q0 protection" if q == 0 else "normal Q1 protection" if s in NORMAL else "unfitted failed Q1"
        report[f"{s}_q{q}"] = {**evidence, "role": role, "full50": measurements(h,parent,delta,0,50),
                               "first12": measurements(h,parent,delta,0,KEEP), "token49": measurements(h,parent,delta,49,50)}
    output.mkdir(parents=True, exist_ok=True)
    alarm.original.publish(output / "edit_plan.json", plan)
    receipt = {"schema": "wsp-alarmclock-protected-readout-repair", "compiled_only": True, "original_sha256": alarm.original.BASE,
               **identity, "native_probe_sha256": hashes, "compiler_sha256": alarm.original.digest(Path(__file__)),
               "plan_sha256": alarm.original.digest(output / "edit_plan.json"), "repair_seeds": repairs, "native_keep_tokens": [0,KEEP],
               "protected_q0": ROSTER, "protected_normal_q1": NORMAL, "fit_metric": "six normalized velocity coordinates per Euler call",
               "hurt_seeds": hurts, "hurt_weight": args.hurt_weight, "repair_weight": args.repair_weight,
               "group_weights": "Q0 and normal Q1 protection each sum to one. The repaired Q1 group uses repair_weight. Each hurt seed has the specified relative weight in both protection groups.",
               "scope": "All fifty returned control tokens enter the fit even after original success. V4 targets are the weight change projected on original native hidden states; these are not the V4 closed-loop hidden states.",
               "solve": info, "changed_bf16_words": len(entries), "fixed_original_readout": report}
    alarm.original.publish(output / "design_receipt.json", receipt)
    print(json.dumps({k: receipt[k] for k in ("plan_sha256","v4_plan_sha256","repair_seeds","changed_bf16_words")}), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan-only", required=True, action="store_true")
    for name in ("probe", "v4-plan", "output"):
        p.add_argument("--"+name, type=Path, required=True)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--native-head-slice", type=Path)
    p.add_argument("--repair-seeds", type=int, nargs="+", default=[3300014])
    p.add_argument("--hurt-seeds", type=int, nargs="+", default=list(HURT))
    p.add_argument("--hurt-weight", type=float, default=3., help="Relative scene weight for each regression in Q0 and Q1, from 3 to 8")
    p.add_argument("--repair-weight", type=float, default=1., help="Relative weight on the original repair direction in early Q1")
    p.add_argument("--phase2-dir", type=Path, default=Path(__file__).resolve().parents[1]/"phase2")
    run(p.parse_args())


if __name__ == "__main__":
    main()
