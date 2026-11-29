#!/usr/bin/env python3
"""Summarize the official outcomes of a fully verified locked RoboTwin split.

Each model arm is compared with the original on the same frozen cases. The
four paired outcome counts and the baseline denominators determine the effects.
The paired delta interval uses exact binomial bounds for the discordance rate
and the repair fraction among discordant pairs. McNemar uses a two-sided exact
conditional binomial test. Inference is per task and fixed condition.

An optional frozen JSON analysis plan may specify random_edit_arms and
target_failure_modes. Its file digest must equal the plan digest in the model
lock. The output is aggregate only. Run it in the independent evaluator's
private process with the evaluator's authorized archive and receipts.
"""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean, median

import split_manifest as locked
from paired_eval import OUTCOMES, exact_mcnemar
from summarize import DEFAULT_CATALOG, audit_evidence, digest_json, is_sha256, official_tasks, require


SCHEMA = "wsp-phase6-locked-pair-effects-v1"
ANALYSIS_SCHEMA = "wsp-phase6-analysis-v1"
BASELINE = "original"
ALPHA = 0.05
UNCLASSIFIED = "unclassified"
FAILURE_MODES = {
    "no_sampled_finger_contact_with_press_object",
    "sampled_contacts_outside_press_region",
    "sampled_in_region_without_required_close_command",
    "sampled_joint_below_required_threshold",
    "sampled_object_below_required_height",
    "no_sampled_finger_contact_with_any_task_actor",
}


def binomial_cdf(count, total, p):
    if p <= 0 or count >= total:
        return 1.0
    if p >= 1:
        return 0.0
    log_p, log_not_p = math.log(p), math.log1p(-p)
    log_total = math.lgamma(total + 1)
    log_terms = [log_total - math.lgamma(k + 1) - math.lgamma(total - k + 1) + k * log_p + (total - k) * log_not_p
                 for k in range(count + 1)]
    largest = max(log_terms)
    return min(1.0, math.exp(largest) * math.fsum(math.exp(term - largest) for term in log_terms))


def binomial_upper(count, total, tail):
    if count == total:
        return 1.0
    if count == 0:
        return -math.expm1(math.log(tail) / total)
    lower, upper = 0.0, 1.0
    for _ in range(53):
        mid = (lower + upper) / 2
        if binomial_cdf(count, total, mid) > tail:
            lower = mid
        else:
            upper = mid
    return upper


@lru_cache(maxsize=4096)
def clopper_pearson(count, total, alpha):
    if total == 0:
        return None
    tail = alpha / 2
    return 1 - binomial_upper(total - count, total, tail), binomial_upper(count, total, tail)


def paired_delta_interval(repaired, regressed, total):
    discordance = repaired + regressed
    frequency = clopper_pearson(discordance, total, ALPHA / 2)
    direction = clopper_pearson(repaired, discordance, ALPHA / 2) if discordance else (0.0, 1.0)
    endpoints = [freq * (2 * frac - 1) for freq in frequency for frac in direction]
    return [100 * min(endpoints), 100 * max(endpoints)]


def proportion(count, denominator, *, interval=False):
    data = {"count": count, "denominator": denominator, "rate": count / denominator if denominator else None}
    if interval:
        data["exact_95_interval"] = clopper_pearson(count, denominator, ALPHA)
    return data


def rate_change(original, candidate, total):
    return {"denominator_each_arm": total, "original_count": original, "candidate_count": candidate,
            "original_rate": original / total, "candidate_rate": candidate / total,
            "delta_pp": 100 * (candidate - original) / total}


def failure_changes(pairs, targets):
    baseline = Counter(a["failure_mode"] for a, _ in pairs if not a["success"])
    candidate = Counter(b["failure_mode"] for _, b in pairs if not b["success"])
    total = len(pairs)
    changes = {mode: rate_change(baseline[mode], candidate[mode], total)
               for mode in sorted(baseline.keys() | candidate.keys())}
    classified_both = [(a["failure_mode"], b["failure_mode"]) for a, b in pairs if not a["success"] and not b["success"]
                       and a["failure_mode"] != UNCLASSIFIED and b["failure_mode"] != UNCLASSIFIED]
    summary = {"modes": changes, "both_fail_classified_in_both_arms": len(classified_both),
               "classification_changed_in_both_failures": sum(a != b for a, b in classified_both)}
    if targets:
        summary["target_observed_failure_incidence"] = rate_change(sum(baseline[mode] for mode in targets),
                                                                  sum(candidate[mode] for mode in targets), total)
        others = FAILURE_MODES.difference(targets)
        summary["nontarget_classified_failure_incidence"] = rate_change(sum(baseline[mode] for mode in others),
                                                                       sum(candidate[mode] for mode in others), total)
        summary["unclassified_failure_incidence"] = rate_change(baseline[UNCLASSIFIED], candidate[UNCLASSIFIED], total)
    return summary


def effect_summary(pairs, *, infer=True, targets=()):
    require(bool(pairs), "no complete paired outcomes for this comparison")
    outcomes = Counter(OUTCOMES[a["success"], b["success"]] for a, b in pairs)
    counts = {label: outcomes[label] for label in OUTCOMES.values()}
    n = len(pairs)
    repaired, regressed, both = counts["repaired"], counts["regressed"], counts["both_succeed"]
    original_success, candidate_success = both + regressed, both + repaired
    original_failures = n - original_success
    jointly_successful = [b["timesteps"] - a["timesteps"] for a, b in pairs if a["success"] and b["success"]]
    result = {"pairs": n, "paired_counts": counts,
              "original_success": proportion(original_success, n), "original_failures": original_failures,
              "candidate_success": proportion(candidate_success, n),
              "repair_among_original_failures": proportion(repaired, original_failures, interval=infer),
              "damage_among_original_successes": proportion(regressed, original_success, interval=infer),
              "delta_successes": repaired - regressed, "success_rate_delta_pp": 100 * (repaired - regressed) / n,
              "failure_changes": failure_changes(pairs, targets),
              "successful_pair_action_steps": {"pairs": len(jointly_successful),
                                               "median_delta": median(jointly_successful) if jointly_successful else None}}
    if infer:
        p = exact_mcnemar(counts)
        test = {"discordant_pairs": repaired + regressed, "two_sided_p": p if p else None}
        if p == 0.0:
            tail = sum(math.comb(repaired + regressed, k) for k in range(min(repaired, regressed) + 1))
            test["log10_two_sided_p"] = math.log10(2 * tail) - (repaired + regressed) * math.log10(2)
        result["paired_delta_exact_conservative_95_interval_pp"] = paired_delta_interval(repaired, regressed, n)
        result["exact_mcnemar"] = test
    return result


def analysis_design(path, lock, official):
    if path is None:
        return [], {}
    payload = path.read_bytes()
    require(hashlib.sha256(payload).hexdigest() == lock["analysis_plan_sha256"], "analysis plan differs from the frozen digest")
    design = json.loads(payload)
    require(isinstance(design, dict) and design.get("schema") == ANALYSIS_SCHEMA,
            "optional analysis metadata must use the frozen Phase VI JSON format")
    random_arms = design.get("random_edit_arms", [])
    require(isinstance(random_arms, list) and len(random_arms) == len(set(random_arms))
            and set(random_arms) <= lock["arms"].keys() - {BASELINE}, "invalid frozen Random Edit arm list")
    require(len({lock["arms"][name] for name in random_arms}) == len(random_arms),
            "the declared Random Edit arms repeat a model digest")
    targets = design.get("target_failure_modes", {})
    require(isinstance(targets, dict) and set(targets) <= official
            and all(isinstance(modes, list) and modes and set(modes) <= FAILURE_MODES for modes in targets.values()),
            "frozen target modes must be recognized Atlas labels for official tasks")
    return random_arms, targets


def snapshot_outcomes(roots, planned, arms):
    records = {arm: {} for arm in arms}
    snapshot = {}

    def capture(path):
        payload = path.read_bytes()
        snapshot[path] = hashlib.sha256(payload).hexdigest()
        return json.loads(payload)

    for path in locked.archive_runs(roots):
        protocol = capture(path)["protocol"]
        arm = protocol["arm"]["variant"]
        require(arm in records, "result archive contains a model arm outside the lock")
        condition = locked.condition_from_run(protocol)
        for commit in path.parent.glob("*/rollouts/*/episode.json"):
            episode = capture(commit)
            require(type(episode.get("official_success")) is bool, "result has no official Boolean outcome")
            key = locked.exact_key({**episode, "condition": condition})
            require(key in planned and key not in records[arm], "unexpected or duplicated scored scene in a frozen arm")
            companion = commit.parent / "atlas.json"
            snapshot[companion] = locked.file_digest(companion) if companion.is_file() else None
            records[arm][key] = (path.parent, commit, episode)
    require(all(per_arm.keys() == planned.keys() for per_arm in records.values()),
            "the frozen results are missing complete pairs for one or more model arms")
    return records, snapshot


def audited_outcomes(records):
    by_arm = {}
    for arm, cases in records.items():
        outcomes = {}
        for key, (root, path, episode) in cases.items():
            success = episode["official_success"]
            mode = UNCLASSIFIED
            if not success:
                audited = audit_evidence(root, path, episode, "matched", quick=False)
                label = audited.get("failure_mode")
                if label in FAILURE_MODES and not audited["evidence_gaps"]:
                    mode = label
            outcomes[key] = {"success": success, "timesteps": episode["timesteps"], "failure_mode": mode}
        by_arm[arm] = outcomes
    return by_arm


def build_report(private, receipt, lock, role, pairing, outcomes, random_arms, targets):
    planned = {locked.exact_key(scene): scene for scene in private["splits"][role]["scenes"]}
    strata = defaultdict(lambda: defaultdict(list))
    for key in sorted(planned):
        task, condition_hash, _ = key
        strata[task][condition_hash].append(key)
    baseline = outcomes[BASELINE]
    per_arm = {}
    for arm, candidate in outcomes.items():
        if arm == BASELINE:
            continue
        task_reports = {}
        for task, conditions in sorted(strata.items()):
            tables = []
            for keys in conditions.values():
                stats = effect_summary([(baseline[key], candidate[key]) for key in keys], targets=targets.get(task, ()))
                tables.append({"condition": planned[keys[0]]["condition"], **stats})
            if len(tables) == 1:
                task_reports[task], = tables
            else:
                pooled = [(baseline[key], candidate[key]) for keys in conditions.values() for key in keys]
                task_reports[task] = {**effect_summary(pooled, infer=False, targets=targets.get(task, ())), "by_condition": tables}
        pooled = effect_summary([(baseline[key], candidate[key]) for key in planned], infer=False)
        per_arm[arm] = {"per_task": task_reports, "pooled_scene_counts": pooled,
                        "equal_task_weight_mean_delta_pp": fmean(row["success_rate_delta_pp"] for row in task_reports.values())}
    result = {"schema": SCHEMA, "split": role, "study_commitment_sha256": receipt["commitment_sha256"],
              "candidate_lock_sha256": digest_json(lock), "analysis_plan_sha256": lock["analysis_plan_sha256"],
              "pairing_audit": pairing, "per_arm": per_arm}
    if random_arms:
        result["random_edit_family"] = {"arms": random_arms, "verified_cases_per_arm": len(planned), "per_task": {
            task: {"arm_effects_pp": {name: per_arm[name]["per_task"][task]["success_rate_delta_pp"] for name in random_arms},
                   "median_arm_effect_pp": median(per_arm[name]["per_task"][task]["success_rate_delta_pp"] for name in random_arms)}
            for task in sorted(strata)}}
    result["methods"] = {
        "counts": "Official episode outcomes matched by frozen task, condition and effective scene internally.",
        "paired_interval": "Clopper-Pearson bounds at 97.5% for Pr(discordant) and Pr(repair | discordant), mapped jointly to the paired difference. Bonferroni gives at least 95% joint coverage.",
        "exact_test": "Two-sided McNemar. Double the Binomial(discordant pairs, 0.5) lower tail through min(repaired, regressed), capped at one. Per-task and per-condition p-values are unadjusted.",
        "failure_modes": "Known Atlas modes with audited episode and physics artifacts. All unclassified failures remain in the incidence denominator.",
        "aggregation": "Across tasks or conditions, pooled effects are descriptive. Random Edit arm effects reuse the same locked scenes.",
    }
    return result


def summarize(args):
    official = set(official_tasks(args.catalog))
    private, receipt = locked.read_locked(args.private, args.public)
    lock = locked.read_candidate_lock(locked.candidate_lock_path(args.private), receipt)
    require(digest_json(lock) == args.expect_candidate_lock, "candidate lock differs from its independently recorded digest")
    random_arms, targets = analysis_design(args.analysis_plan, lock, official)
    planned = {locked.exact_key(scene): scene for scene in private["splits"][args.split]["scenes"]}
    require(bool(planned), "the frozen split contains no planned cases")
    records, snapshot = snapshot_outcomes(args.result_root, planned, lock["arms"])
    observed = locked.observed_registry(args.observed_root, args.observed_registry, args.prior_private, official)
    pairing = locked.verify_results(args.result_root, private, lock["arms"], args.split, official,
                                    candidate_lock_sha256=args.expect_candidate_lock, observed=observed)
    outcomes = audited_outcomes(records)
    require(all((locked.file_digest(path) if path.is_file() else None) == checksum for path, checksum in snapshot.items()),
            "scored outcome or diagnostic metadata changed during verification")
    return build_report(private, receipt, lock, args.split, pairing, outcomes, random_arms, targets)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    parser.add_argument("--private", type=Path, required=True)
    parser.add_argument("--public", type=Path, required=True)
    parser.add_argument("--expect-candidate-lock", required=True)
    parser.add_argument("--split", choices=("held_out", "regression"), default="held_out")
    parser.add_argument("--result-root", type=Path, action="append", required=True)
    parser.add_argument("--analysis-plan", type=Path, help="Optional frozen Phase VI JSON with declared control arms and target modes")
    parser.add_argument("--output", type=Path, help="Write the aggregate receipt to a new file instead of stdout")
    locked.add_observed_options(parser)
    args = parser.parse_args()
    if not is_sha256(args.expect_candidate_lock):
        parser.error("provide the independently recorded SHA-256 of the candidate lock")
    args.private = args.private.resolve()
    args.public = args.public.resolve()
    try:
        report = summarize(args)
        if args.output:
            locked.write_exclusive(args.output, report)
        else:
            locked.output(report)
    except (AttributeError, OSError, KeyError, TypeError, json.JSONDecodeError):
        parser.exit(2, "Locked pair analysis could not complete the archive and receipt checks.\n")
    except ValueError as error:
        parser.exit(2, f"Locked pair analysis failed. {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
