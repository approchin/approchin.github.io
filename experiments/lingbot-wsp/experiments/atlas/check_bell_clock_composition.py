#!/usr/bin/env python3
"""Run a public parameter-only composition, exact rollback and overlap rejection on CPU."""
import argparse
import gzip
import io
import json
import os
from pathlib import Path
import tarfile
import tempfile

import numpy as np

import audit_public_patch_overlap as audit
from compose_disjoint_edits import compose
from summarize import CHECKPOINT_SHA, read_object, require, write_report


CLOCK_SHA = "c8635d5a3cd9875927fe467479b62a87270dfd8476d75f2db2acc155f6b50fb4"
HAMMER_SHA = "ac773e67088b88d053859e84aa5e775f42f246ff72eb8c07fee8d6c98d7dc82e"
SHA = audit.sha
HERE = Path(__file__).resolve()


def explicit_plan_words(plan_path, headers):
    plan = read_object(plan_path)
    require(plan["base_sha256"] == CHECKPOINT_SHA and plan["version"] == 1, "Wrong sparse plan base")
    words = {}
    for edit in plan["edits"]:
        require(edit["op"] == "sparse_set", "Expected only direct replacements")
        start, shape = headers[edit["tensor"]]
        for entry in edit["entries"]:
            offset = start+4*int(np.ravel_multi_index(tuple(entry["index"]), shape))
            require(offset not in words, "Repeated tensor word in the emitted positive plan")
            words[offset] = int(np.asarray(entry["value"], dtype="<f4").view("<u4"))
    return words


def apply_words(state, entries, reverse=False):
    for offset, pair in entries.items():
        before, after = pair[::-1] if reverse else pair
        require(state[offset] == before, "A guarded word differs from its expected input bits")
        state[offset] = after


def stage_parent(src, directory, label, archive, prefix, plan_member, headers):
    delta = (archive,prefix+"candidate_delta.npz")
    receipt = (archive,prefix+"candidate_receipt.json")
    plan = (archive,plan_member)
    measured = audit.read_patch(src,label,delta,receipt,headers,plan)
    plan_path = directory/(label+"-plan.json")
    receipt_path = directory/(label+"-receipt.json")
    plan_path.write_bytes(src.read(*plan))
    receipt_path.write_bytes(src.read(*receipt))
    return measured,plan_path,receipt_path


def verify_hammer_rejection(src, scratch, bell, headers):
    material = src.json(audit.HAMMER,"hammer_materialize_receipt.json")
    patch_receipt = src.json(audit.HAMMER,"hammer_patch_receipt.json")
    h = audit.read_patch(src,"hammer",("hammer_anchor_forward.npz",),(audit.HAMMER,"hammer_patch_receipt.json"),headers)
    require(h.digest == HAMMER_SHA, "Wrong original hammer candidate")
    plan_path = scratch/"hammer-plan.json"
    write_report(material["plan"],plan_path)
    require(SHA(plan_path.read_bytes()) == material["plan_sha256"] and
            material["base"]["files"]["model.safetensors"]["sha256"] == CHECKPOINT_SHA and
            material["output"]["files"]["model.safetensors"]["sha256"] == h.digest, "Historical hammer plan identity changed")
    require(explicit_plan_words(plan_path,headers) == {o:a for o,(_,a) in h.words.items()}, "Hammer authored replacements differ from the recorded patch")
    receipt_path = scratch/"hammer-composer-adapter.json"
    write_report({**patch_receipt, "plan_sha256":material["plan_sha256"]},receipt_path)
    common = bell[0].words.keys() & h.words
    require(common and all(bell[0].words[o][0] == h.words[o][0] for o in common), "Conflicting original on shared coordinates")
    target = scratch/"rejected"
    try:
        compose([bell[1],plan_path],[bell[2],receipt_path],target)
    except ValueError as error:
        first = material["plan"]["edits"][0]
        coord = (first["tensor"],*first["entries"][0]["index"])
        require(str(error) == f"Weight overlap at {coord}" and not target.exists(), "Unexpected negative-control rejection")
        return {"input_sha256":h.digest,"patch_sha256":h.info["patch_sha256"],
                "authored_hammer_plan_sha256":material["plan_sha256"], "adapted_receipt_sha256":SHA(receipt_path.read_bytes()),
                "receipt_adapter":"Original legacy patch receipt plus the verified original plan SHA from its materialization receipt.",
                "actual_composer_exception":type(error).__name__, "actual_message":str(error),
                "shared_storage_words":len(common), "different_after_bits":sum(bell[0].words[o][1] != h.words[o][1] for o in common),
                "output_emitted":False}
    raise ValueError("The shared-coordinate negative control was accepted")


def check_orders(output, parents, headers):
    a, b = parents
    require(not a[0].words.keys() & b[0].words, "Bell and Clock unexpectedly overlap")
    pairs = a[0].words | b[0].words
    before = {o:v[0] for o,v in pairs.items()}
    expected = {o:v[1] for o,v in pairs.items()}
    offsets = np.asarray(sorted(pairs),dtype="<i8")
    published = {}
    for order, specs in (("bell_then_clock",parents),("clock_then_bell",parents[::-1])):
        folder = output/order
        compose([p[1] for p in specs],[p[2] for p in specs],folder)
        plan = folder/"edit_plan.json"
        receipt = read_object(folder/"composition_receipt.json")
        require(receipt["plan_sha256"] == SHA(plan.read_bytes()) and receipt["overlapping_words"] == 0 and
                receipt["planned_words"] == len(pairs) and explicit_plan_words(plan,headers) == expected, "Incorrect emitted plan")
        state = before.copy()
        for p in specs:
            apply_words(state,p[0].words)
        require(state == expected, "Parent application differs in this order")
        for p in reversed(specs):
            apply_words(state,p[0].words,reverse=True)
        require(state == before, "The original word patterns were not restored")
        published[order] = {"plan_sha256":receipt["plan_sha256"], "composition_receipt_sha256":SHA((folder/"composition_receipt.json").read_bytes()),
                            "plan_relative":str(plan.relative_to(output)), "exact_guarded_forward_and_reverse":True}
    to_bits = lambda state: np.asarray([state[int(o)] for o in offsets],dtype="<u4")
    old, new = to_bits(before),to_bits(expected)
    old_bf, new_bf = (audit.bf16_values(v.view("<f4")).view("<u4") for v in (old,new))
    parent_checks = {}
    for p,_,_ in parents:
        pos = np.array(sorted(p.words), dtype="<i8")
        ix = np.searchsorted(offsets,pos)
        for column,stored,rounded in ((0,old,old_bf),(1,new,new_bf)):
            src = np.array([p.words[int(o)][column] for o in pos], dtype="<u4")
            require(np.array_equal(offsets[ix],pos) and np.array_equal(src,stored[ix]) and
                    np.array_equal(audit.bf16_values(src.view("<f4")).view("<u4"),rounded[ix]), "Parent BF16 or F32 has changed")
        parent_checks[p.label] = {"candidate_sha256":p.digest,"patch_sha256":p.info["patch_sha256"],
                                  "exact_original_and_replacement_f32_words":len(pos),
                                  "exact_original_and_replacement_bf16_words":len(pos),
                                  "changed_after_bf16_load":int(np.count_nonzero(old_bf[ix] != new_bf[ix]))}
    table = output/"reversible_parameter_words.npz"
    with table.open("xb") as stream:
        np.savez_compressed(stream, base_sha256=np.frombuffer(CHECKPOINT_SHA.encode(),dtype="u1"), offsets=offsets,
                            original_f32_bits=old, replacement_f32_bits=new)
    with np.load(table,allow_pickle=False) as saved:
        require(saved["base_sha256"].tobytes().decode() == CHECKPOINT_SHA and
                all(np.array_equal(saved[k],v) for k,v in (("offsets",offsets),("original_f32_bits",old),("replacement_f32_bits",new))),
                "Reversible table changed on readback")
        loaded = {int(o):(int(x),int(y)) for o,x,y in zip(saved["offsets"], saved["original_f32_bits"], saved["replacement_f32_bits"])}
    state = before.copy()
    apply_words(state,loaded)
    require(state == expected, "Published table forward failed")
    apply_words(state,loaded,reverse=True)
    require(state == before, "Published table rollback failed")
    return {"orders":published,"parent_checks":parent_checks,"reversible_table_sha256":SHA(table.read_bytes()),
            "canonical_offsets_le_i64_sha256":SHA(offsets.tobytes()),"canonical_original_le_u32_sha256":SHA(old.tobytes()),
            "canonical_replacements_le_u32_sha256":SHA(new.tobytes()),"canonical_bf16_replacements_widened_le_u32_sha256":SHA(new_bf.tobytes()),
            "storage_words":len(old),"bf16_effective_words":int(np.count_nonzero(old_bf != new_bf)),
            "read_back_table_bit_exact_rollback":True}


def package(scratch):
    path = scratch/"bell_clock_parameter_check.tgz"
    contents = {str(p.relative_to(scratch)):p for p in scratch.rglob("*") if p.is_file()}
    for code in (HERE, HERE.with_name("audit_public_patch_overlap.py"), HERE.with_name("compose_disjoint_edits.py"),
                 HERE.with_name("summarize.py"), HERE.parents[1]/"phase2"/"weight_edit.py"):
        contents["WSP/"+str(code.relative_to(HERE.parents[1]))] = code
    with path.open("xb") as stream, gzip.GzipFile(filename="",fileobj=stream,mode="wb",mtime=0) as zipped:
        with tarfile.open(fileobj=zipped,mode="w") as tar:
            for name,source in sorted(contents.items()):
                data = source.read_bytes()
                info = tarfile.TarInfo(name)
                info.size = len(data)
                info.mode = 0o644
                tar.addfile(info,io.BytesIO(data))
    return path.name


def run(root, output):
    require(not output.exists() and output.parent.is_dir(), "Use a new output directory")
    src = audit.PublicSources(root)
    source_proof = src.json("bell_bilateral_live_word_and_tensor_proof.json")
    require(source_proof["base_read_only"] and source_proof["base_sha256"] == CHECKPOINT_SHA and
            source_proof["edited_sha256"] == audit.BELL_SHA, "Wrong public Bell base proof")
    headers = {k:(v["absolute_start"],tuple(v["shape"])) for k,v in source_proof["tensor_headers"].items()}
    # The publicly verified legacy F32 patch also includes the original action head's file offsets/shape.
    audit.read_patch(src,"readout_header",("projection_repair_v4.npz",),("v4_patch_receipt.json",),headers)
    with tempfile.TemporaryDirectory(dir=output.parent) as work, tempfile.TemporaryDirectory() as staging:
        temp = Path(work)/"publish"
        temp.mkdir()
        staged = Path(staging)
        bell = stage_parent(src,staged,"bell_bilateral",audit.BELL,"pilot/weights/","composition/edit_plan.json",headers)
        clock = stage_parent(src,staged,"clock_v6",audit.CLOCK6,"weights/","compiled_plan/edit_plan.json",headers)
        require(bell[0].digest == audit.BELL_SHA and clock[0].digest == CLOCK_SHA and
                bell[0].info["patch_sha256"] == source_proof["patch_sha256"], "Wrong frozen parent checkpoint")
        positive = check_orders(temp,[bell,clock],headers)
        negative = verify_hammer_rejection(src,staged,bell,headers)
        receipt = {"schema":"wsp-public-bell-clock-parameter-method-check-v1","base_sha256":CHECKPOINT_SHA,
                   "scope":"Exact parameter-space order and rollback check on the public original's sparse word projection.",
                   "full_model_materialized":False,"joint_checkpoint_sha256":None,"policy_calls":0,"combined_official_rollouts":0,
                   "source_members_sha256":src.used,"composer_sha256":SHA(HERE.with_name("compose_disjoint_edits.py").read_bytes()),
                   "adapter_sha256":SHA(HERE.read_bytes()),"bell_clock":positive,"bell_hammer_rejection":negative}
        write_report(receipt,temp/"method_check.json")
        name = package(temp)
        os.rename(temp,output)
    return {"bundle":str(output/name),"bundle_sha256":SHA((output/name).read_bytes()),
            "method_receipt_sha256":SHA((output/"method_check.json").read_bytes()), "forward_plan_sha256":positive["orders"]["bell_then_clock"]["plan_sha256"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.archive_root,args.output_dir)))
