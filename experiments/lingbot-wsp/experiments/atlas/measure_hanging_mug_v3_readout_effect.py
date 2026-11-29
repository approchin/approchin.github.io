#!/usr/bin/env python3
"""Measure the direct V3 readout change on archived original Mug activations."""

import argparse
import io
import json
from pathlib import Path
import tarfile

from stage_hanging_mug_v3_ablation import GROUPS, V3_MODEL_SHA, V3_PATCH_SHA, bf16_values, np, v3_readout_words
from summarize import CHECKPOINT_SHA, require, write_report

from paired_eval import hash_file
from replay_probe import ACTION_WINDOWS, DENOISE_BANDS, MODEL_TO_ROBOT, STATS


ARCHIVE_SHA = "4394610d4244d68ce47daf636afa2ff6847140af2a2aec78ad863b61ed5a443f"
V2_MODEL_SHA = "ef0dd7490c5af70d633cee418fd6df96d80f00e2cab9fb64a949e6bc184d7f74"
RIGHT_ARM = slice(7, 13)
LEFT_ARM = slice(0, 6)
GRIPPERS = (6, 13)


def observed(archive):
    require(hash_file(archive) == ARCHIVE_SHA, "Unexpected archived Mug replay")
    with tarfile.open(archive, "r:gz") as bundle:
        summary = json.load(bundle.extractfile("hanging_mug/summary.json"))
        arrays = io.BytesIO(bundle.extractfile("hanging_mug/activations.npz").read())
    rows = summary["observations"]
    require(summary["task"] == "hanging_mug" and summary["original_sha256"] == CHECKPOINT_SHA
            and summary["candidate_sha256"] == V2_MODEL_SHA and summary["all_original_actions_exact"] is True
            and summary["first_case_hook_output_exact"] is True and len(rows) == 7
            and tuple(summary["velocity_internal_indices_in_robot_order"]) == MODEL_TO_ROBOT
            and tuple(map(tuple, summary["denoise_call_bands"])) == DENOISE_BANDS
            and tuple(map(tuple, summary["action_token_windows"])) == ACTION_WINDOWS
            and tuple(summary["feature_stats"]) == STATS, "Replay provenance or activation axes differ")
    with np.load(arrays, allow_pickle=False) as values:
        require(np.array_equal(values["original_action"], values["saved_action"]), "Original replay commands differ")
        hidden = values["action_hidden"]
        grip = values["observed_state"][:, 13]
    require(hidden.shape == (len(rows), len(DENOISE_BANDS), len(ACTION_WINDOWS), len(STATS), 768)
            and np.isfinite(hidden).all() and np.isfinite(grip).all(), "Malformed original activations")
    return rows, hidden[:, :, :, 0].astype(np.float64), grip


def responses(delta, hidden):
    shape, _, rows, columns, changes = v3_readout_words(delta)
    before = bf16_values(changes["base_bits"].copy().view("<f4")).astype(np.float64)
    after = bf16_values(changes["edited_bits"].copy().view("<f4")).astype(np.float64)
    weights = np.zeros(shape, dtype=np.float64)
    weights[rows, columns] = after - before
    model_rows = list(MODEL_TO_ROBOT)
    effects = {name: np.einsum("fbkc,vc->fbkv", hidden[..., list(group)], weights[model_rows][:, list(group)])
               for name, group in GROUPS.items()}
    combined = np.einsum("fbkc,vc->fbkv", hidden, weights[model_rows])
    require(np.allclose(effects["mug_only"] + effects["remove_mug"], combined, rtol=0, atol=1e-12)
            and np.all(combined[..., list(GRIPPERS)] == 0), "V3 readout split or gripper rows differ")
    return {**effects, "full_v3": combined}


def measure(archive, delta):
    observed_rows, hidden, grip = observed(archive)
    effects = responses(delta, hidden)
    durations = np.outer([b - a for a, b in DENOISE_BANDS], [b - a for a, b in ACTION_WINDOWS])
    mass = durations / durations.sum()

    def weighed_product(x, y):
        return float(np.sum(mass * np.sum(x * y, axis=-1)))

    records = []
    for i, row in enumerate(observed_rows):
        result = {"scene_seed": row["scene_seed"], "query": row["chunk_index"], "asset": row["asset"],
                  "original_episode_success": row["official_success"], "original_right_gripper_at_input": float(grip[i]),
                  "observation_sha256": row["snapshot_sha256"], "initial_noise_sha256": row["initial_flow_noise_sha256"]}
        for name, values in effects.items():
            right, left = values[i, ..., RIGHT_ARM], values[i, ..., LEFT_ARM]
            result[name] = {"right_arm_weighted_rms_of_bin_mean_delta": weighed_product(right, right)**0.5,
                            "left_arm_weighted_rms_of_bin_mean_delta": weighed_product(left, left)**0.5,
                            "bin_mean_velocity_delta_in_robot_order": values[i].tolist()}
        a, b = (effects[name][i, ..., RIGHT_ARM] for name in GROUPS)
        norm = (weighed_product(a, a) * weighed_product(b, b))**0.5
        result["right_arm_weighted_cosine_between_components"] = weighed_product(a, b) / norm if norm else None
        records.append(result)
    return {"schema": "wsp-mug-v3-frozen-readout-effect-v1", "archived_replay_sha256": ARCHIVE_SHA,
            "base_sha256": CHECKPOINT_SHA, "v3_model_sha256": V3_MODEL_SHA, "v3_patch_sha256": V3_PATCH_SHA,
            "method": "Apply exact BF16 readout deltas to means of recorded original hidden states. Weight the bins by their denoise-call and action-token counts.",
            "scope": "Historical Clean development. Direct linear response before policy feedback or robot dynamics. Different mug assets between the two observed episodes.",
            "denoise_call_bands": DENOISE_BANDS, "action_token_bands": ACTION_WINDOWS,
            "both_gripper_rows_direct_delta_zero": True, "fresh_policy_calls": 0, "fresh_simulator_rollouts": 0,
            "records": records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("replay-archive", "v3-delta", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    args = parser.parse_args()
    write_report(measure(args.replay_archive, args.v3_delta), args.output)


if __name__ == "__main__":
    main()
