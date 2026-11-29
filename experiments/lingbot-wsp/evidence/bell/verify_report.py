#!/usr/bin/env python3
"""Independently audit the released, seed-free Bell aggregate and contact report."""

import argparse
import hashlib
import json
import math
from pathlib import Path


COUNTS = {"original":150,"proposed":150,"reverse_readout":40,"random_13":40,
          "random_29":40,"random_47":40,"left_only":40,"right_only":40}
CELLS = ("both_fail", "repaired", "regressed", "both_succeed")
Q1 = ("both_q1", "identical_q1_input_and_bf16_noise", "both_executed_all_four",
      "contact_history_complete", "precontact_in_both", "fk_and_tcp_measured")
MILESTONES = ("first_either_hand_contact_action", "first_active_hand_contact_action",
              "first_contact_inside_scoring_box_action", "first_sampled_press_condition_action")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def near(value, expected):
    return value is None if expected is None else type(value) in (float,int) and math.isclose(
        value,expected,rel_tol=1e-10,abs_tol=1e-10)


def exact_interval(k, n, alpha):
    if not n:
        return None

    def upper(count):
        if count == n:
            return 1.
        lo, hi = 0., 1.
        coefficients = [math.comb(n,j) for j in range(count+1)]
        for _ in range(55):
            p = (lo + hi) / 2
            mass = math.fsum(c * p**j * (1-p)**(n-j) for j,c in enumerate(coefficients))
            if mass > alpha/2:
                lo = p
            else:
                hi = p
        return (lo + hi) / 2

    return (1-upper(n-k),upper(k))


def endpoint(data, count, denom, infer=False):
    require(data["count"]==count and data["denominator"]==denom and near(data["rate"],count/denom if denom else None),
            "Success, repair or regression rate disagrees with its cells")
    if infer:
        interval = exact_interval(count,denom,0.05)
        observed = data["exact_95_interval"]
        require(observed is None if interval is None else len(observed)==2 and all(near(a,b) for a,b in zip(observed,interval)),
                "Individual exact interval disagrees")


def effect(row, n, infer=False):
    cells = row["paired_counts"]
    require(set(cells)==set(CELLS) and all(type(v) is int and v>=0 for v in cells.values())
            and row["pairs"]==sum(cells.values())==n, "Incomplete paired outcomes")
    ff, repair, harm, ss = (cells[k] for k in CELLS)
    before, after = ss+harm, ss+repair
    endpoint(row["original_success"],before,n)
    endpoint(row["candidate_success"],after,n)
    endpoint(row["repair_among_original_failures"],repair,ff+repair,infer)
    endpoint(row["damage_among_original_successes"],harm,before,infer)
    endpoint(row["retention"],ss,before)
    require(row["original_failures"]==n-before and row["delta_successes"]==repair-harm
            and near(row["success_rate_delta_pp"],100*(repair-harm)/n), "Success delta disagrees with paired counts")
    failure = row["failure_changes"]
    for metric,count in (("original_count",n-before),("candidate_count",n-after)):
        require(sum(failure[k][metric] for k in ("target_observed_failure_incidence","nontarget_classified_failure_incidence",
                    "unclassified_failure_incidence"))==count, "Failure incidences omit paired failures")
    if infer:
        discordant = repair+harm
        tail = sum(math.comb(discordant,k) for k in range(min(repair,harm)+1))
        p = min(1.,2*tail/(2**discordant))
        test = row["exact_mcnemar"]
        require(test["discordant_pairs"]==discordant and near(test["two_sided_p"],p),"McNemar p differs from exact binomial tail")
        q = exact_interval(discordant,n,.025)
        f = exact_interval(repair,discordant,.025) if discordant else (0.,1.)
        corners = [100*i*(2*j-1) for i in q for j in f]
        ci = row["paired_delta_exact_conservative_95_interval_pp"]
        require(len(ci)==2 and all(near(a,b) for a,b in zip(ci,(min(corners),max(corners)))),
                "Conservative paired effect interval differs")
    return {"pairs":n,"reference_success":before,"comparison_success":after,"repaired":repair,"regressed":harm,
            "delta_pp":row["success_rate_delta_pp"]}


def motion(summary, n):
    q = summary["q1_motion"]
    counts = [q["coverage"][k] for k in ("pairs",*Q1)]
    require(counts[0]==n and all(type(x) is int and x>=0 for x in counts)
            and all(b<=a for a,b in zip(counts,counts[1:])),"Q1 evidence does not form a decreasing coverage funnel")
    require(sum(q["first_missing_or_excluded_reason"].values())==n-counts[-1]
            and summary["failure"]["pairs"]==n,"Mechanistic exclusions do not reconcile with the comparative roster")
    return counts[-1]


def audit(bundle, contact):
    require(bundle["schema"]=="wsp-completed-native-bell-aggregate-v1" and bundle["assigned_rollouts"]==COUNTS,
            "Expected the released aggregate of the frozen Bell study")
    native = bundle["native"]
    require(native["verified"] is True and native["primary_audit"]["scenes_per_arm"]==150,"Native primary verification missing")
    result = native["effects"]
    supplemental = bundle["phase6_supplement"]["effects"]
    require(set(result)==set(supplemental)==COUNTS.keys()-{"original"},"Incomplete controls in the release")
    primary = effect(result["proposed"]["vs_original"],150,infer=True)
    primary["matched_q1"] = motion(supplemental["proposed"]["vs_original"],150)
    controls = {}
    shared_original, shared_proposed = set(),set()
    for arm in sorted(result.keys()-{"proposed"}):
        first = effect(result[arm]["vs_original"],40)
        second = effect(result[arm]["vs_proposed_on_same_subset"],40)
        require(first["comparison_success"]==second["comparison_success"],"Control outcome count changes with reference arm")
        first["matched_q1"] = motion(supplemental[arm]["vs_original"],40)
        second["matched_q1"] = motion(supplemental[arm]["vs_proposed_on_same_subset"],40)
        controls[arm] = {"vs_original":first,"vs_proposed_on_same_subset":second}
        shared_original.add(first["reference_success"])
        shared_proposed.add(second["reference_success"])
    require(len(shared_original)==len(shared_proposed)==1,"Controls disagree about the shared forty-scene subset")
    if contact is not None:
        require(contact["native_verified_aggregate_sha256"]==bundle["native_aggregate_sha256"]
                and set(contact["effects"])==set(result),"Contact release differs from the native comparison set")
        for arm, comparisons in contact["effects"].items():
            require(set(comparisons)==set(result[arm]) & {"vs_original","vs_proposed_on_same_subset"},
                    "Contact release omits a frozen comparison")
            for name, summary in comparisons.items():
                row = summary["all_pairs"]
                n = row["pairs_with_complete_action_end_evidence"]
                require(row["total_pairs"]==COUNTS[arm] and n<=row["total_pairs"], "Contact coverage differs from its assigned arm")
                for key in MILESTONES:
                    e = row["milestones"][key]
                    require(e["reached_both"]+e["gain"]==e["reached_comparison"]
                            and e["reached_both"]+e["loss"]==e["reached_reference"]
                            and sum(e[k] for k in ("reached_both","gain","loss","reached_neither"))==n,
                            "Contact milestone gains and losses do not reconcile")
    return {"primary":primary,"controls":controls,"contact_release_audited":contact is not None}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("aggregate",type=Path)
    p.add_argument("--contact",type=Path)
    p.add_argument("--output",type=Path,required=True)
    args = p.parse_args()
    raw = args.aggregate.read_bytes()
    report = audit(json.loads(raw),json.loads(args.contact.read_bytes()) if args.contact else None)
    with args.output.open("x",encoding="utf-8") as stream:
        print(json.dumps({"release_bytes_sha256":hashlib.sha256(raw).hexdigest(),**report},indent=2),file=stream)


if __name__ == "__main__":
    main()
