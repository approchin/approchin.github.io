#!/usr/bin/env python3
"""Plan the static left-arm readout against each matched success's measured button-relative height."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

import compile_alarmclock_q1_readout as v4
import measure_alarmclock as physics


check = v4.original.check
FAILED = {pair[0] for pair in v4.PAIRS}


def paths(source, cases, frames=10, inputs=physics.inputs):
    records = {}
    for _, raw, ep in inputs(source):
        seed = ep["actual_seed"]
        if (seed, 1) not in cases:
            continue
        x, commands, proof = cases[seed, 1]
        meta = json.loads(raw["atlas.json"])
        check(seed not in records and ep["run_seed"] == 32 and ep["scene_parameters"]["{a}"] == "left"
              and ep["scene_parameters"]["{A}"] == proof["asset"] and ep["official_success"] == proof["success"]
              and meta["telemetry"]["status"] == "complete"
              and meta["telemetry"]["sha256"] == v4.sha(raw["physics.jsonl.gz"]), "Unmatched physical source")
        trajectory = [json.loads(line) for line in raw["trajectory.jsonl"].splitlines()]
        q1 = next(q for q in trajectory if q["event"] == "paired_query" and q["chunk_index"] == 1)
        issued = [r for r in trajectory if r["event"] == "executed_action"]
        n = proof.get("executed_tokens", proof.get("executed_among_first10"))
        wire = np.asarray([r["action"][:6] for r in issued[50:50+n]], dtype="<f4")
        check(q1["timestep"] == 50 and q1["noise"]["sha256"] == proof["initial_flow_noise_sha256"]
              and wire.tobytes() == commands[:n].astype("<f4").tobytes(), "Q1 native noise or issued arm targets differ")
        events = [json.loads(v) for v in gzip.decompress(raw["physics.jsonl.gz"]).splitlines()]
        header = events[0]["state"]
        states = [event["state"] for event in events[1:] if event["event"] == "executed_action"]
        check([s["action_index"] for s in states] == list(range(ep["timesteps"]))
              and not any(s.get("missing") for s in states), "Incomplete action-end samples")
        ref = header["task_reference"]
        check(ref["actor"] == "alarm" and ref["contact_point_id"] == 0 and ref["closed_command_side"] == "left"
              and ref["half_widths_m"] == [.03]*3, "Unexpected official button reference")
        center = np.asarray(ref["center_world_m"])
        rel = 1000 * (np.asarray([s["tcp_world"]["left"][:3] for s in states]) - center)
        fingers = header["grippers"]["left"]
        labels = set(fingers["driven_contact_bodies"] + fingers["fixed_contact_bodies"])
        body = header["actors"]["alarm"]["body"]
        first, button = None, None
        for t, state in enumerate(states):
            contacts = physics.alarm_contacts(state, body, labels)
            if contacts and first is None:
                first = t
            if button is None and state["grippers"]["left"]["command"] < .2 and any(
                    np.all(np.abs(np.asarray(point) - center) < .03) for point in contacts):
                button = t
        check(not physics.alarm_contacts(header["state"], body, labels)
              and (first is None if seed in FAILED else 50 < first == button < 50+frames),
              "Unexpected contact in preregistered native pair")
        records[seed] = {"center": center, "z": rel[50:50+frames, 2], "t49_xyz_mm": rel[49].tolist(),
                         "z50_to_59_mm": rel[50:60, 2].tolist(), "first_left_alarm_contact": first,
                         "first_left_button_contact": button, "telemetry_sha256": meta["telemetry"]["sha256"],
                         "trajectory_sha256": v4.sha(raw["trajectory.jsonl"])}
    check(len(records) == 6, "Expected the six paired original physics episodes")
    return records


def goals_for_pairs(cases, geometry, arm, limits, scales):
    goals, details = {}, {}
    for failed, donor in v4.PAIRS:
        _, action, _ = cases[failed, 1]
        source, successful = geometry[failed], geometry[donor]
        end = successful["first_left_button_contact"] - 50
        check(1 <= end < len(successful["z"]), "Censored donor contact")
        calibrated = np.zeros_like(action)
        target_z, required = [], []
        for t in range(1, end + 1):
            q = action[t]
            native = arm.forward(q)[0] @ arm.tcp_offset
            native_relative_z = 1000 * (native[2, 3] - source["center"][2])
            desired_z = float(successful["z"][t])
            distance = desired_z - native_relative_z
            calibrated[t] = (v4.world_z_ik(arm, limits, q, distance) - q) / scales
            target_z.append(desired_z)
            required.append(float(distance))
        goals[failed] = (calibrated, end)
        details[str(failed)] = {"donor": donor, "common_executed_absolute": [50, 50+end],
                                "protected_first": 50, "target_absolute_actions": list(range(51, 51+end)),
                                "donor_measured_button_relative_z_mm": target_z,
                                "needed_world_z_shift_from_original_recipient_command_mm": required,
                                "unpaired_recipient_tokens_after_donor_end": list(range(end+1, len(action)))}
    return goals, details


def fit(cases, goals):
    xs, ys = [], []
    for (seed, query), (x, _, _) in cases.items():
        if query == 1 and seed in goals:
            target, end = goals[seed]
            # Keep the first target. Weight the measured approach equally; leave censored tails out of the fit.
            weights = np.r_[.5, np.full(end, .5/end)]
            x, target = x[:end+1], target[:end+1]
        else:
            weights = np.full(10, .1)
            target = np.zeros((10, 6))
        xs.append(np.sqrt(weights[:, None]) * x)
        ys.append(np.sqrt(weights[:, None]) * target)
    X, Y = np.concatenate(xs), np.concatenate(ys)
    gram = np.einsum("ih,jh->ij", X, X, optimize=False)
    ridge = float(np.linalg.eigvalsh(gram)[-1]) * v4.RIDGE_FRACTION
    check(np.isfinite(ridge) and ridge > 0., "Invalid frozen design")
    coeff = np.linalg.solve(gram + ridge * np.eye(len(gram)), Y)
    delta = np.einsum("ih,ik->kh", X, coeff, optimize=False)
    check(np.isfinite(delta).all(), "Nonfinite readout solution")
    return delta, ridge


def run(args):
    output = args.output.resolve()
    for source in (args.probe, args.physics, args.checkpoint, args.native_head_slice):
        if source is not None:
            p = source.resolve()
            check(output != p and not output.is_relative_to(p) and not p.is_relative_to(output), "Keep outputs separate")
    check(v4.original.digest(args.stats) == v4.original.STATS, "Wrong original normalization")
    stats = v4.original.read(args.stats)["norm_stats"]["action.arm.position"]
    scales = ((np.asarray(stats["q99"]) - np.asarray(stats["q01"]) + 1e-6)/2)[v4.LEFT]
    if args.checkpoint:
        native = v4.original.bf(v4.read_head(args.checkpoint.resolve(), args.phase2_dir)).astype(float)
    else:
        check(v4.original.digest(args.native_head_slice) == v4.HEAD_SLICE, "Incorrect native BF16 head slice")
        with np.load(args.native_head_slice, allow_pickle=False) as trace:
            native = trace["out_weight"].astype(float)
    cases = v4.captures(args.probe)
    geometry = paths(args.physics, cases)
    arm = v4.arms_from_urdf(args.urdf)["left"]
    goals, pairs = goals_for_pairs(cases, geometry, arm, v4.left_limits(args.urdf), scales)
    delta, ridge = fit(cases, goals)
    next_head = v4.original.bf(native + delta)
    effective = next_head.astype(float) - native
    rows, cols = np.nonzero(effective)
    check(len(rows) > 0, "The native BF16 correction is zero")
    entries = [{"index": [int(v4.LEFT[i]), int(j)], "value": float(next_head[i,j])} for i, j in zip(rows, cols)]
    plan = {"version": 1, "base_sha256": v4.original.BASE, "description": "Alarm-clock Q1 same-asset donor-height approach.",
            "edits": [{"tensor": v4.HEAD, "op": "sparse_set", "entries": entries,
                       "reason": "One offline readout solve on absolute button-relative measured donor heights up to contact."}]}
    output.mkdir(parents=True, exist_ok=True)
    v4.original.publish(output / "edit_plan.json", plan)
    result = {}
    for (seed, query), case in cases.items():
        summary = v4.fixed_measurement(case, effective, scales, arm)
        if query == 1:
            x, action, _ = case
            dq = np.einsum("th,kh->tk", x, effective) * scales
            z = [float(1000*((arm.forward(q)[0] @ arm.tcp_offset)[2,3] - geometry[seed]["center"][2])) for q in action+dq]
            summary["all_ten_frozen_command_button_relative_z_mm"] = z
        result[f"{seed}_q{query}"] = {**case[2], **summary}
    report = {"schema": "wsp-alarmclock-q1-donor-height-v5", "compiled_only": True, "original_sha256": v4.original.BASE,
              "plan_sha256": v4.original.digest(output/"edit_plan.json"), "compiler_sha256": v4.original.digest(Path(__file__)),
              "urdf_sha256": v4.original.digest(args.urdf), "stats_sha256": v4.original.STATS,
              "probe_manifest_sha256": v4.MANIFEST, "capture_audit_sha256": v4.AUDIT,
              "changed_bf16_entries": len(entries), "head_rows": v4.LEFT.tolist(), "ridge": ridge,
              "relative_ridge": v4.RIDGE_FRACTION, "pairs": pairs,
              "physics": {str(s): {k:v for k,v in item.items() if k not in {"z","center"}} for s,item in geometry.items()},
              "frozen_path": result, "n_unique_scenes": len({s for s,q in cases}),
              "scope": "Targets use donor measured world Z minus its button Z in the common executed prefix, with recipient native XY and orientation. Contact ends each donor. Later recipient commands have no direct fit target. Q0 protections cover only tokens 0..9 of five scenes. Terminal Q0 drift, touch and success require a true rollout."}
    v4.original.publish(output/"design_receipt.json", report)
    print(json.dumps({k: report[k] for k in ("plan_sha256", "changed_bf16_entries")}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan-only", action="store_true", required=True)
    for name in ("probe", "physics", "stats", "urdf", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    weight = parser.add_mutually_exclusive_group(required=True)
    weight.add_argument("--checkpoint", type=Path)
    weight.add_argument("--native-head-slice", type=Path)
    parser.add_argument("--phase2-dir", type=Path, default=Path(__file__).resolve().parents[1]/"phase2")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
