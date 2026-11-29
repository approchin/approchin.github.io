#!/usr/bin/env python3
"""Compare actual reversible F32 and BF16 edits from public WSP experiments on CPU."""
import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile

import numpy as np

from summarize import CHECKPOINT_SHA, require, write_report

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase2"))
from weight_edit import bf16_values


BELL_SHA = "3486b93bac37a735ed809cd3632202a7318a48ff54166b11d1eaae0c6a6bbd5b"
BELL = "lingbot_bell_l4_bilateral_closed_loop.tgz"
HAMMER = "hammer_anchor_closed_loop_evidence.tgz"
BOTTLE1 = "bottle_q0_astra_weight_pilot_paired_v1.tgz"
CLOCK6 = "lingbot_alarmclock_v6_l4_weights.tgz"
HISTORICAL = "historical_shared_readout_v4"
BITS = np.dtype("<u4")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


class PublicSources:
    def __init__(self, root):
        self.root = root
        self.used = {}

    def read(self, name, member=None):
        path = self.root / name
        if member is None:
            value = path.read_bytes()
        else:
            with tarfile.open(path, "r:gz") as bundle:
                value = bundle.extractfile(member).read()
        label = name if member is None else name+"::"+member
        self.used[label] = sha(value)
        return value

    def json(self, name, member=None):
        return json.loads(self.read(name, member))


@dataclass
class Patch:
    label: str
    digest: str
    words: dict
    info: dict


def read_patch(src, label, patch_ref, receipt_ref, headers, plan_ref=None):
    raw = src.read(*patch_ref)
    receipt = src.json(*receipt_ref)
    require(receipt["base_sha256"] == CHECKPOINT_SHA and receipt["patch_sha256"] == sha(raw)
            and receipt["patch_bytes"] == len(raw), "Unbound patch bytes or original")
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        meta = json.loads(z["metadata"].tobytes())
        if "changes" in z:
            edit = meta["edit_receipt"]
            require(meta["format"] == "lingbot-wsp-f32-delta-v1" and
                    edit["base"]["files"]["model.safetensors"]["sha256"] == CHECKPOINT_SHA and
                    edit["output"]["files"]["model.safetensors"]["sha256"] == receipt["edited_sha256"]
                    and edit["rollback"]["model_sha256"] == CHECKPOINT_SHA, "Old-format patch identity differs")
            records = z["changes"]
            require(records.dtype == np.dtype([("position","<u8"),("base_bits","<u4"),("edited_bits","<u4")])
                    and meta["data_start"] == edit["base"]["header_bytes"]+8 == 229096, "Old-format coordinates differ")
            offsets = meta["data_start"] + 4*records["position"]
            before, after = records["base_bits"], records["edited_bits"]
            require(meta["change_count"] == len(records), "Wrong old-format word count")
            plan_sha = edit["plan_sha256"]
            for tensor, spec in edit["tensor_diffs"].items():
                require(spec["dtype"] == "F32" and spec["file_byte_offsets"] == [meta["data_start"]+n for n in spec["data_offsets"]],
                        "Wrong tensor byte range")
                header = (spec["file_byte_offsets"][0], tuple(spec["shape"]))
                require(tensor not in headers or headers[tensor] == header, "Tensor headers conflict")
                headers[tensor] = header
        else:
            require(meta["schema"] == "wsp-single-pass-sparse-exploration-v1"
                    and all(receipt[k] == v for k,v in meta.items()), "Sparse patch metadata differs")
            plan_sha = meta["plan_sha256"]
            offsets, before, after = z["offsets"], z["before"], z["after"]
        require(before.dtype == after.dtype == BITS and offsets.ndim == 1 and before.shape == after.shape == offsets.shape
                and len(before) == receipt["changed_words"] and np.all(offsets[1:] > offsets[:-1])
                and np.all(offsets % 4 == 0) and np.all(before != after), "Invalid changed words")
        require(all(np.isfinite(a.view("<f4")).all() for a in (before, after)), "Nonfinite stored weights")
        words = {int(p): (int(a),int(b)) for p,a,b in zip(offsets,before,after)}
    if plan_ref:
        plan_raw = src.read(*plan_ref)
        require(sha(plan_raw) == plan_sha, "Archived plan digest differs")
        plan = json.loads(plan_raw)
        require(plan["base_sha256"] == CHECKPOINT_SHA, "Wrong plan original")
        planned = {}
        for e in plan["edits"]:
            start, shape = headers[e["tensor"]]
            require(e["op"] == "sparse_set", "Expected static replacement plan")
            for entry in e["entries"]:
                offset = start + 4*int(np.ravel_multi_index(tuple(entry["index"]), shape))
                require(offset not in planned, "Duplicate planned coordinate")
                planned[offset] = int(np.float32(entry["value"]).view(BITS))
        require(words.keys() == planned.keys() and all(v[1] == planned[p] for p,v in words.items()),
                "Materialized bits do not reproduce the archived sparse plan")
    tensors = Counter(address(p,headers)[0] for p in words)
    rb, ra = (bf16_values(a.view("<f4")) for a in (before,after))
    bf_word_count = int(np.count_nonzero(rb.view(BITS) != ra.view(BITS)))
    require(receipt.get("bf16_changed_words",bf_word_count) == bf_word_count, "BF16 count differs from receipt")
    info = {"base_sha256": CHECKPOINT_SHA, "candidate_sha256": receipt["edited_sha256"], "patch_sha256": sha(raw),
            "patch_file": list(patch_ref), "receipt": list(receipt_ref), "explicit_plan_checked": bool(plan_ref),
            "changed_storage_words": len(words), "changed_bf16_words": bf_word_count, "tensor_word_counts": dict(tensors),
            "delta_fp32_l2": float(np.linalg.norm(after.view("<f4").astype(float)-before.view("<f4").astype(float))),
            "delta_bf16_l2": float(np.linalg.norm(ra.astype(float)-rb.astype(float)))}
    return Patch(label,receipt["edited_sha256"],words,info)


def address(offset, headers):
    for name,(start,shape) in headers.items():
        if start <= offset < start+4*int(np.prod(shape)):
            return name, [int(i) for i in np.unravel_index((offset-start)//4,shape)]
    raise ValueError("Stored word outside verified tensor headers")


def arrays(a, b, offsets):
    ba, aa, ab = [], [], []
    for p in offsets:
        left, right = a.words.get(p), b.words.get(p)
        if left and right:
            require(left[0] == right[0], "Original stored bits differ on shared coordinate")
        old = (left or right)[0]
        ba.append(old)
        aa.append(left[1] if left else old)
        ab.append(right[1] if right else old)
    return [np.asarray(v, dtype=BITS).view("<f4") for v in (ba,aa,ab)]


def metrics(base, a, b, shared):
    orig, left, right = (v.astype(float) for v in (base,a,b))
    da, db = left-orig, right-orig
    x,y = da[shared],db[shared]
    scale = np.linalg.norm(x)*np.linalg.norm(y)
    return {"equal_shared_destinations": int(np.sum(a[shared].view(BITS) == b[shared].view(BITS))),
            "different_shared_destinations": int(np.sum(a[shared].view(BITS) != b[shared].view(BITS))),
            "both_effective_shared": int(np.sum((x != 0) & (y != 0))),
            "opposite_shared_delta_signs": int(np.sum(x*y < 0)),
            "shared_delta_cosine": float(np.dot(x,y)/scale) if scale else None,
            "left_shared_l2": float(np.linalg.norm(x)), "right_shared_l2": float(np.linalg.norm(y)),
            "shared_sum_l2": float(np.linalg.norm(x+y)), "overwrite_order_difference_l2": float(np.linalg.norm(x-y)),
            "union_individual_delta_sum_l2": float(np.linalg.norm(da+db))}


def compare(a,b,headers):
    common = a.words.keys() & b.words
    offsets = sorted(a.words.keys() | b.words)
    mask = np.array([p in common for p in offsets], dtype=bool)
    base, left, right = arrays(a,b,offsets)
    rounded = [bf16_values(v) for v in (base,left,right)]
    # Compute one base-relative readout in float64, round once to F32 storage,
    # then apply the policy's original BF16 load cast. No checkpoint is written.
    addition_f32 = (left.astype(float)+right.astype(float)-base.astype(float)).astype("<f4")
    stored = addition_f32.astype(float)-base.astype(float)
    bf_effect = bf16_values(addition_f32).astype(float)-rounded[0].astype(float)
    independent_bf = rounded[1].astype(float)+rounded[2].astype(float)-2*rounded[0].astype(float)
    grouped = {}
    for p in sorted(common):
        tensor,idx = address(p,headers)
        group = grouped.setdefault(tensor, {"shared":0, "different_fp32":0})
        group["shared"] += 1
        group["different_fp32"] += int(a.words[p][1] != b.words[p][1])
    examples = []
    for i in np.argsort(-np.abs(left.astype(float)-right.astype(float))*mask, kind="stable"):
        if not mask[i] or left[i] == right[i] or len(examples) == 3:
            break
        tensor,idx = address(offsets[i],headers)
        examples.append({"tensor": tensor, "index":idx, "file_byte_offset": offsets[i],
                         "original": float(base[i]), "left": float(left[i]), "right": float(right[i])})
    return {"left": a.label, "right": b.label, "shared_storage_words": len(common), "union_storage_words": len(offsets),
            "same_original_bits_all_shared": True, "shared_tensors": grouped,
            "fp32": metrics(base,left,right,mask), "bf16": metrics(*rounded,mask),
            "hypothetical_native_addition": {"fp32_delta_l2":float(np.linalg.norm(stored)), "bf16_delta_l2":float(np.linalg.norm(bf_effect)),
                  "bf16_delta_vs_sum_of_individually_rounded_deltas_l2":float(np.linalg.norm(bf_effect-independent_bf))},
            "largest_shared_destination_differences": examples}


def quick(src, patch, tar, member="paired/quick_pair_summary.json"):
    d = src.json(tar, member)
    require(d["candidate_sha256"] == patch.digest and d["complete"], "Public closed-loop identity differs")
    return {k: d[k] for k in ("task","planned","paired","required_pairs","original_successes_paired","candidate_successes_paired",
                               "repaired","regressed","repaired_of_2","retained_of_2","repaired_of_3","retained_of_3") if k in d}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    s = PublicSources(args.archive_root)
    proof = s.json("bell_bilateral_live_word_and_tensor_proof.json")
    require(proof["base_read_only"] and proof["base_sha256"] == CHECKPOINT_SHA and proof["edited_sha256"] == BELL_SHA,
            "Wrong publicly verified Bell weight digest")
    headers = {k:(v["absolute_start"],tuple(v["shape"])) for k,v in proof["tensor_headers"].items()}
    patches = {}

    def add(label, raw, receipt, plan=None):
        patches[label] = read_patch(s,label,raw,receipt,headers,plan)
        return patches[label]

    hist = add(HISTORICAL,("projection_repair_v4.npz",),("v4_patch_receipt.json",))
    hammer = add("hammer_anchor",("hammer_anchor_forward.npz",),(HAMMER,"hammer_patch_receipt.json"))
    def packed(label, name, folder, plan):
        return add(label,(name,folder+"candidate_delta.npz"),(name,folder+"candidate_receipt.json"),(name,plan))
    bell = packed("bell_bilateral", BELL,"pilot/weights/","composition/edit_plan.json")
    require(bell.digest == BELL_SHA and bell.info["patch_sha256"] == proof["patch_sha256"] and
            bell.info["changed_storage_words"] == proof["exact_words_compared_each"], "Bell word audit differs")
    rp = "lingbot_bell_hover_l4_unit_design_and_patch_v1.tgz"
    lp = "lingbot_bell_left_l4_closed_loop.tgz"
    right = packed("bell_right_1906",rp,"pilot/weights/","factorized/edit_plan.json")
    left = packed("bell_left_1648",lp,"pilot/weights/","factorized/edit_plan.json")
    comp = s.json(BELL,"composition/composition_receipt.json")
    require(comp["plan_sha256"] == proof["plan_sha256"] and comp["base_sha256"] == CHECKPOINT_SHA and
            all(parent["candidate_sha256"] == p.digest and parent["patch_sha256"] == p.info["patch_sha256"]
                for parent,p in zip(comp["parent_candidates"],(right,left))) and len(comp["parent_candidates"]) == 2 and
            not right.words.keys() & left.words and right.words | left.words == bell.words, "Original Bell union is different")
    bottle1 = packed("bottle_v1",BOTTLE1,"","edit_plan.json")
    specs = (("bottle_v2","bottle_q0_phase_v2_screen.tgz","","compiled_plan/edit_plan.json"),
             ("bottle_v3","bottle_q0_readout_v3_screen.tgz","","compiled_plan/edit_plan.json"),
             ("clock_v4","alarmclock_press_v4_screen.tgz","","edit_plan.json"),
             ("clock_v5","lingbot_alarmclock_protected_v5_l4_weights.tgz","weights/","compiled_plan/edit_plan.json"),
             ("clock_v6",CLOCK6,"weights/","compiled_plan/edit_plan.json"))
    for name, archive, folder, plan in specs:
        p = packed(name,archive,folder,plan)
        p.info["closed_loop"] = [quick(s,p,archive.replace("_weights.tgz","_closed_loop.tgz"))]
    clock6 = patches["clock_v6"]
    clock6.info["closed_loop"].append(quick(s,clock6,"lingbot_alarmclock_v6_l4_expanded_closed_loop.tgz"))
    hr = s.json(HAMMER,"hammer_anchor_closed_loop_result.json")
    hs = s.json(HAMMER,"candidate_anchor_trial/server-source.json")
    require(hs["model_sha256"] == hammer.digest and hr["matched_exactly"], "Wrong hammer closed-loop identity")
    hammer.info["closed_loop"] = [{"scope":hr["scope"], "reference_success":hr["reference"]["official_success"],
                                  "candidate_success":hr["candidate"]["official_success"]}]
    b1 = s.json(BOTTLE1,"closed_loop/trial_summary.json")
    require(b1["candidate_sha256"] == bottle1.digest and all(i["status"] == "paired" for i in b1["pairs"]),
            "Wrong bottle V1 development trial")
    bottle1.info["closed_loop"] = [{"pairs":len(b1["pairs"]),
        "repaired":sum(i["candidate_success"] and not i["original_success"] for i in b1["pairs"]),
        "retained":sum(i["candidate_success"] and i["original_success"] for i in b1["pairs"])}]
    prev = s.json("v4_remote_final_results.json")["variants"]["repair"]
    fit = s.json("v4_projection_fit.json")
    require(prev["candidate_sha256"] == hist.digest and fit["original_sha256"] == CHECKPOINT_SHA and
            prev["verified_tasks"] == 50, "Historical multi-task readout provenance differs")
    hist.info["closed_loop"] = [{"shared_fit_tasks":fit["fit_tasks"],"official_development_tasks":prev["verified_tasks"],
                               "original_success":prev["successes"]["original"],"candidate_success":prev["successes"]["candidate"]}]
    public = s.json("bell48_validation_effect_summary.json")
    require(public["candidate_sha256"] == bell.digest, "Wrong public Bell score digest")
    bell.info["closed_loop"] = [quick(s,bell,BELL,"pilot/paired/quick_pair_summary.json"),
           {k:v for k,v in public["groups"]["all48"]["all"].items() if k in ("n","original_success","edited_success","repair","regress")}]
    bell.info["clock_with_bell_only"] = quick(s,bell,"lingbot_bell_alarmclock_retention_closed_loop.tgz")
    for parent,name in ((left,lp),(right,"lingbot_bell_hover_l4_unit_closed_loop_v1.tgz")):
        parent.info["closed_loop"] = [quick(s,parent,name,"pilot/paired/quick_pair_summary.json")]
    others = [hammer,bottle1,*(patches[n] for n,_,_,_ in specs),hist]
    comparison = [compare(bell,p,headers) for p in others]
    interactions = [compare(clock6,patches["bottle_v3"],headers),compare(hammer,patches["bottle_v2"],headers)]
    deferred = "lingbot_alarmclock_v7_multiscene_cpu_screen.tgz"
    v7 = s.json(deferred, "screen_decision.json")
    require(s.json(deferred, "compiled_plan/design_receipt.json")["compiled_only"] is True and
            v7["status"] == "screened_on_fixed_native_reads", "Clock V7 disposition differs")
    write_report({"schema":"wsp-public-cross-task-weight-conflicts-v1","base_sha256":CHECKPOINT_SHA,
        "scope":"Public materialized reversible patches. Sole checkpoint union verified here is the frozen Bell left and right pair. The cross-task sums are arithmetic on recorded changes; no cross-task combined model was evaluated or materialized here.",
        "coordinates":"Absolute F32 file-byte offsets verified against F32 tensor headers. Both original bit patterns must match at every compared shared address. Sparse plans with archived coordinates were checked word by word.",
        "metrics":"Overwrite-order difference is the L2 distance between A-last and B-last destinations on shared coordinates. Additive hypothetical sums original-relative numerical F32 deltas once, stores F32, then rounds each endpoint to BF16 nearest-even. Cosine is calculated only on the storage intersection.",
        "patches":{k:p.info for k,p in patches.items()},"bell_parent_composition":{"disjoint":True,"exact_before_and_after_union":True,"changed_storage_words":len(bell.words)},
        "bell_vs_other_edits":comparison,"other_cross_task_collisions":interactions,
        "excluded":{"clock_v7_compiled_plan_only":v7,
                    "rollback_scope":"The selected archives establish reversible patches. No active checkpoint switch or executed recovery is inferred from the patch's undo field."},
        "source_member_sha256":s.used}, args.output)


if __name__ == "__main__":
    main()
