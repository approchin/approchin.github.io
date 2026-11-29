#!/usr/bin/env python3
"""Locate storage conflicts between the Mug, Bell and AlarmClock edits."""

import argparse
from pathlib import Path

from audit_public_patch_overlap import BELL, BELL_SHA, CLOCK6, Patch, PublicSources, address, compare, read_patch
from stage_hanging_mug_v3_ablation import GROUPS, TENSOR, V3_MODEL_SHA, V3_PATCH_SHA, bf16_values, np, v3_readout_words
from summarize import CHECKPOINT_SHA, read_object, require, write_report

from paired_eval import hash_file
from replay_probe import MODEL_TO_ROBOT


SOURCE_HASHES = {
    BELL: "f33413b242c4583d84754bb22aa8de414f6f185f6d9e3b8712c6f99bfc48d31e",
    CLOCK6: "35661f1eb40e486442485d83f39d48f30e81f5e1fb52c43d4105f189e492159f",
    "bell_bilateral_live_word_and_tensor_proof.json": "57fd6590db2333f83d5f79651c0e68c78cfaff58b2fd5f7c27a64f5017bbd493",
}
CLOCK_SHA = "c8635d5a3cd9875927fe467479b62a87270dfd8476d75f2db2acc155f6b50fb4"
ORIGINAL_DATA_START = 229096
FIXED_READOUT_REPORT_SHA = "85794692328f31e2f22eeb1ac1953bd49f2b2d97f4c4c523bed9c33b95ed27f3"


def audit(root, delta):
    require(all(hash_file(root / name) == expected for name, expected in SOURCE_HASHES.items()),
            "Public Bell or Clock patch source changed")
    src = PublicSources(root)
    proof = src.json("bell_bilateral_live_word_and_tensor_proof.json")
    require(proof["base_read_only"] and proof["base_sha256"] == CHECKPOINT_SHA and proof["edited_sha256"] == BELL_SHA,
            "Unexpected original checkpoint or published Bell candidate")
    headers = {name: (item["absolute_start"], tuple(item["shape"])) for name, item in proof["tensor_headers"].items()}
    shape, positions, _, columns, changes = v3_readout_words(delta)
    offsets = ORIGINAL_DATA_START + 4 * changes["position"].astype(np.int64)
    start, = np.unique(offsets - 4 * positions)
    header = int(start), shape
    require(headers.get(TENSOR, header) == header, "V3 readout header differs")
    headers[TENSOR] = header
    bell = read_patch(src, "bell_bilateral", (BELL, "pilot/weights/candidate_delta.npz"),
                      (BELL, "pilot/weights/candidate_receipt.json"), headers, (BELL, "composition/edit_plan.json"))
    clock = read_patch(src, "clock_v6", (CLOCK6, "weights/candidate_delta.npz"),
                       (CLOCK6, "weights/candidate_receipt.json"), headers, (CLOCK6, "compiled_plan/edit_plan.json"))
    require(bell.digest == BELL_SHA and bell.info["patch_sha256"] == proof["patch_sha256"]
            and clock.digest == CLOCK_SHA, "Wrong Bell or AlarmClock candidate bytes")
    masks = {"full_v3": np.ones(len(offsets), dtype=bool),
             **{label: np.isin(columns, group) for label, group in GROUPS.items()}}
    v3 = {}
    for label, mask in masks.items():
        words = {int(offset): (int(a), int(b)) for offset, a, b in
                 zip(offsets[mask], changes["base_bits"][mask], changes["edited_bits"][mask])}
        v3[label] = Patch(label, V3_MODEL_SHA, words, {})
    require(not (v3["mug_only"].words.keys() & v3["remove_mug"].words.keys())
            and v3["mug_only"].words | v3["remove_mug"].words == v3["full_v3"].words,
            "V3 components do not exactly partition the archived edit")
    pairs = []
    for part in v3.values():
        for other in (bell, clock):
            shared = sorted(part.words.keys() & other.words.keys())
            result = compare(part, other, headers)
            result["shared_coordinates"] = [{"tensor": tensor, "index": index}
                                            for tensor, index in (address(offset, headers) for offset in shared)]
            pairs.append(result)
    mug = v3["mug_only"]
    left_rows = set(MODEL_TO_ROBOT[:6])
    right_rows = set(MODEL_TO_ROBOT[7:13])
    mug_left = {offset for offset in mug.words if address(offset, headers)[1][0] in left_rows}
    mug_right = {offset for offset in mug.words if address(offset, headers)[1][0] in right_rows}
    conflict = mug.words.keys() & clock.words.keys()
    after = changes["edited_bits"].copy().view("<f4")
    before = changes["base_bits"].copy().view("<f4")
    norms = bf16_values(after).astype(np.float64) - bf16_values(before).astype(np.float64)
    return {"schema": "wsp-mug-bell-clock-patch-composition-v1", "original_sha256": CHECKPOINT_SHA,
            "historical_v3_sha256": V3_MODEL_SHA,"historical_v3_patch_sha256": V3_PATCH_SHA,
            "source_archive_sha256": SOURCE_HASHES, "source_member_sha256": src.used,
            "patches": {"bell": bell.info, "clock": clock.info,
                        **{name: {"stored_words": len(v3[name].words), "bf16_delta_l2": float(np.linalg.norm(norms[mask]))}
                           for name, mask in masks.items()}},
            "pairs": pairs, "clock_priority_shared_mug_weights": {
                "left_arm_joint_words_replaced": len(mug_left & conflict),
                "all_mug_left_arm_joint_words": len(mug_left),
                "right_arm_joint_words_replaced": len(mug_right & conflict),
                "all_mug_right_arm_joint_words": len(mug_right),
                "meaning": "A Clock-last sparse replacement removes the Mug endpoints at shared coordinates."},
            "scope": "Exact archive weight coordinates and hypothetical BF16 composition. No combined checkpoint or closed-loop outcome."}


def overwritten_effect(path, footprint):
    require(hash_file(path) == FIXED_READOUT_REPORT_SHA, "Unexpected observed Mug readout report")
    data = read_object(path)
    require(data["v3_patch_sha256"] == V3_PATCH_SHA and data["base_sha256"] == CHECKPOINT_SHA
            and footprint["left_arm_joint_words_replaced"] == footprint["all_mug_left_arm_joint_words"]
            and footprint["right_arm_joint_words_replaced"] == 0, "Mug component or overwritten coordinates differ")
    rows = []
    for frame in data["records"]:
        effect = frame["mug_only"]
        left = effect["left_arm_weighted_rms_of_bin_mean_delta"]
        right = effect["right_arm_weighted_rms_of_bin_mean_delta"]
        rows.append({"scene_seed": frame["scene_seed"], "query": frame["query"],
                     "original_success": frame["original_episode_success"],
                     "left_mug_effect_replaced_by_clock_last": left, "right_mug_effect_retained": right,
                     "left_to_right_direct_effect_ratio": left / right})
    return {"fixed_readout_report_sha256": FIXED_READOUT_REPORT_SHA, "rows": rows,
            "scope": "Relative BF16 linear readout effects on archived original states, before closed-loop feedback."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("archive-root", "v3-delta", "mug-fixed-readout-report", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.archive_root, args.v3_delta)
    result["clock_priority_shared_mug_weights"]["removed_direct_effect"] = overwritten_effect(
        args.mug_fixed_readout_report, result["clock_priority_shared_mug_weights"])
    write_report(result, args.output)


if __name__ == "__main__":
    main()
