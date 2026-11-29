#!/usr/bin/env python3
"""Compose scored sparse replacement plans that share an original checkpoint."""

import argparse
import hashlib
from pathlib import Path

from summarize import CHECKPOINT_SHA, read_object, require, write_report


def compose(plans, receipts, output):
    require(len(plans) == len(receipts) >= 2, "Provide one materialization receipt per plan")
    seen, edits, parents = set(), [], []
    for plan_path, receipt_path in zip(plans, receipts):
        plan, receipt = read_object(plan_path), read_object(receipt_path)
        plan_sha = hashlib.sha256(plan_path.read_bytes()).hexdigest()
        require(plan["version"] == 1 and plan["base_sha256"] == receipt["base_sha256"] == CHECKPOINT_SHA
                and plan_sha == receipt["plan_sha256"], "The materialized parent plan or original differs")
        parent_start = len(seen)
        for edit in plan["edits"]:
            require(edit["op"] == "sparse_set" and edit["entries"], "Only static sparse replacements can be composed")
            for entry in edit["entries"]:
                coordinate = (edit["tensor"], *entry["index"])
                require(coordinate not in seen, f"Weight overlap at {coordinate}")
                seen.add(coordinate)
            edits.append(edit)
        parents.append({"plan_sha256":plan_sha,"candidate_sha256":receipt["edited_sha256"],
                        "patch_sha256":receipt["patch_sha256"],"planned_words":len(seen)-parent_start})
    output.mkdir(parents=True)
    plan = {"version":1,"base_sha256":CHECKPOINT_SHA,"description":"Disjoint original-based sparse weight replacements",
            "edits":edits}
    write_report(plan,output/"edit_plan.json")
    write_report({"schema":"wsp-disjoint-original-edit-composition-v1","base_sha256":CHECKPOINT_SHA,
                  "parent_candidates":parents,"overlapping_words":0,"planned_words":len(seen),
                  "plan_sha256":hashlib.sha256((output/"edit_plan.json").read_bytes()).hexdigest()},
                 output/"composition_receipt.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plans",type=Path,nargs="+",required=True)
    parser.add_argument("--receipts",type=Path,nargs="+",required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    compose(args.plans,args.receipts,args.output)
