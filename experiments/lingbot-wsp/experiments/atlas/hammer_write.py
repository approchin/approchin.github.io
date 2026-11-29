"""Calibrate one failure-conditioned action-expert write column on frozen observations."""

import json

import numpy as np
import torch

import replay_probe as replay


ANCHOR = (3200000, 2)
FIRST_ACTIONS = 7
MLP = "model.qwenvl_with_expert.qwen_expert.model.layers.35.mlp."


def rms(array):
    return np.sqrt(np.mean(np.square(array), axis=(0, 1)))


def feature_recipe(output, keys, last):
    traces = {key: np.load(output / f"seed{key[0]}_q{key[1]}.npz", allow_pickle=False) for key in keys}
    control_keys = [key for key in keys if key != ANCHOR]
    try:
        target_z = traces[ANCHOR]["down_input"][:, :FIRST_ACTIONS]
        control_z = np.stack([rms(traces[key]["down_input"][:, :FIRST_ACTIONS]) for key in control_keys]).max(0)
        target_strength = rms(target_z)
        down = replay.tensor_array(last.down_proj.weight)
        consistent = np.abs(target_z.mean((0, 1))) >= 0.35 * target_strength
        candidates = np.flatnonzero(consistent & (target_strength >= 0.01) &
                                     (target_strength >= 2.5 * (control_z + 0.001)))
        if len(candidates):
            chosen = int(candidates[np.argmax(target_strength[candidates] / (control_z[candidates] + 0.001))])
            return chosen, None, None, down[:, chosen], {"mode": "natural_unit", "target_rms": float(target_strength[chosen]),
                    "protected_max_rms": float(control_z[chosen])}

        contribution = np.maximum(target_strength, control_z) * np.linalg.norm(down, axis=0)
        unit = int(np.argmin(contribution))
        target = traces[ANCHOR]["gate_input"][:, :FIRST_ACTIONS, :].astype(np.float64)
        bands = ((0, 3), (3, 7), (7, 10))
        target_means = [target[start:stop].mean((0, 1)) for start, stop in bands]
        protected_means = []
        for key in control_keys:
            x = traces[key]["gate_input"][:, :FIRST_ACTIONS, :]
            protected_means.extend(x[start:stop].mean((0, 1)) for start, stop in bands)
        features = np.stack(target_means + protected_means)
        response = np.concatenate((np.full(len(target_means), 2.0), np.zeros(len(protected_means))))
        gram = features @ features.T
        ridge = max(float(np.diag(gram).mean()) * 1e-5, 1e-7)
        gate = features.T @ np.linalg.solve(gram + ridge * np.eye(len(gram)), response)
        center = target.mean((0, 1))
        up = center / max(float(center @ center), 1e-9)
        return unit, gate, up, np.zeros(768, dtype=np.float32), {
            "mode": "written_gate_up_down", "original_donor_max_control_rms": float(control_z[unit]),
            "original_donor_contribution_proxy": float(contribution[unit]),
            "target_gate_prototype_response": (features[:len(target_means)] @ gate).tolist(),
            "protected_gate_prototype_response_max_abs": float(np.abs(features[len(target_means):] @ gate).max()),
        }
    finally:
        for trace in traces.values():
            trace.close()


def vector_edit(tensor, axis, unit, value, purpose):
    values = np.asarray(value, dtype=np.float32).tolist()
    entries = [{"index": [unit, j] if axis == 0 else [j, unit], "value": scalar}
               for j, scalar in enumerate(values)]
    return {"tensor": MLP + tensor + ".weight", "op": "sparse_set", "entries": entries, "reason": purpose}


def calibrate(server, captured, report, output, kinematics_path, recipe_path, device):
    recipe = json.loads(recipe_path.read_text())
    if (recipe.get("status") != "completed" or not recipe.get("output")
            or not recipe.get("model", "").startswith("gpt-6.2-astra")):
        raise ValueError("A completed measured Astra recipe must precede a specialty edit")
    desired = json.loads(kinematics_path.read_text())
    delta = np.zeros(14, dtype=np.float64)
    delta[7:13] = desired["right_delta_q_rad"]
    jacobian = np.asarray(desired["hammer_position_jacobian_m_per_rad"], dtype=np.float64)
    if jacobian.shape != (3, 6) or float((jacobian @ delta[7:13])[0]) >= 0:
        raise ValueError("The measured hammer calibration must point toward negative world x")
    keys = [(item["seed"], item["query"]) for item in report]
    model = server.vla.model
    last = model.qwenvl_with_expert.qwen_expert.model.layers[35].mlp
    unit, gate, up, reference_column, selectivity = feature_recipe(output, keys, last)
    original_gate = last.gate_proj.weight[unit].detach().clone()
    original_up = last.up_proj.weight[unit].detach().clone()
    original_column = last.down_proj.weight[:, unit].detach().clone()
    original_depth = replay.tensor_array(original_column)
    anchors = {key: replay.load_observation(captured[key], np) for key in keys}

    def write(target, value):
        with torch.no_grad():
            target.copy_(torch.as_tensor(value, dtype=target.dtype, device=target.device))

    def result(key):
        output_actions, _ = replay.replay_once(server, captured[key], anchors[key], (), torch, np, device, False)
        return output_actions

    def mean_delta(actions, original):
        return (actions[:FIRST_ACTIONS].astype(np.float64) - original[:FIRST_ACTIONS]).mean(0)

    gate_ops = []
    try:
        if gate is not None:
            write(last.gate_proj.weight[unit], gate)
            write(last.up_proj.weight[unit], up)
            gate_ops = [vector_edit("gate_proj", 0, unit, replay.tensor_array(last.gate_proj.weight[unit]),
                                    "One deterministic activation contrast for the excess +X anchor and protected queries."),
                        vector_edit("up_proj", 0, unit, replay.tensor_array(last.up_proj.weight[unit]),
                                    "Stable signed carrier on the observed target state.")]
        write(last.down_proj.weight[:, unit], reference_column)
        driver_reference = result(ANCHOR)
        base_change = mean_delta(driver_reference, anchors[ANCHOR][1])
        basis, _ = np.linalg.qr(replay.tensor_array(model.action_out_proj.weight)[6:12].astype(np.float64).T)
        step = 0.04
        columns = []
        for direction in basis.T:
            write(last.down_proj.weight[:, unit], reference_column + step * direction)
            columns.append(mean_delta(result(ANCHOR), driver_reference) / step)
        response = np.stack(columns, axis=1)
        system = response.T @ response
        ridge = max(np.trace(system) / 6 * 1e-3, 1e-8)
        coefficient = np.linalg.solve(system + ridge * np.eye(6), response.T @ (delta - base_change))
        direction = basis @ coefficient
        limit = max(0.15, min(0.55, 2 * float(np.linalg.norm(original_depth))))
        fitted_norm = float(np.linalg.norm(direction))
        if fitted_norm > limit:
            direction *= limit / fitted_norm

        replay_results = {}
        plans = {}
        for sign, title in ((1, "forward"), (-1, "reverse")):
            write(last.down_proj.weight[:, unit], reference_column + sign * direction)
            applied = replay.tensor_array(last.down_proj.weight[:, unit])
            if np.array_equal(original_depth, applied):
                raise ValueError("The write column has no difference at BF16 precision")
            plans[title] = {"version": 1, "base_sha256": replay.SOURCE_SHA,
                            "description": f"Astra-informed hammer {title} intervention on terminal expert MLP unit {unit}",
                            "edits": [*gate_ops, vector_edit("down_proj", 1, unit, applied,
                                      "One signed column calibrated by six same-input finite differences and one linear solve.")]}
            rows = []
            for key in keys:
                commands = result(key)
                raw_change = commands.astype(np.float64) - anchors[key][1]
                difference = raw_change[:FIRST_ACTIONS].mean(0)
                rows.append({"seed": key[0], "query": key[1], "first_seven_mean_action_delta": difference.tolist(),
                             "mean_delta_l2": float(np.linalg.norm(difference)),
                             "right_delta_l2": float(np.linalg.norm(difference[7:13])),
                             "max_first_seven_joint_delta_rad": float(np.abs(raw_change[:FIRST_ACTIONS, :][:, [*range(6), *range(7, 13)]]).max()),
                             "max_full_chunk_joint_delta_rad": float(np.abs(raw_change[:, [*range(6), *range(7, 13)]]).max()),
                             "predicted_anchor_hammer_world_delta_m": (jacobian @ difference[7:13]).tolist()
                             if key == ANCHOR else None})
            replay_results[title] = rows
    finally:
        write(last.gate_proj.weight[unit], original_gate)
        write(last.up_proj.weight[unit], original_up)
        write(last.down_proj.weight[:, unit], original_column)

    for title, plan in plans.items():
        (output / f"hammer_{title}_plan.json").write_text(json.dumps(plan, indent=2, allow_nan=False) + "\n")
    measured = {"recipe_id": recipe["id"], "recipe_model": recipe["model"],
                "astra_decision": recipe.get("decision"), "unit": unit, "selection": selectivity,
                "scope": "one-scene development intervention with fixed-input protections",
                "base_change_from_trigger_only": base_change.tolist(), "calibration_evaluations": 6,
                "actuator_response_rank": int(np.linalg.matrix_rank(response)), "column_delta_limit": limit,
                "column_fit_norm_before_limit": fitted_norm, "column_fit_norm": float(np.linalg.norm(direction)),
                "positive_and_reversed_replay": replay_results}
    (output / "hammer_weight_probe_result.json").write_text(json.dumps(measured, indent=2, allow_nan=False) + "\n")
    for title, rows in replay_results.items():
        row = next(item for item in rows if (item["seed"], item["query"]) == ANCHOR)
        print(f"{title} anchor projected hammer delta m", row["predicted_anchor_hammer_world_delta_m"], flush=True)
