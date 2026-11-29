#!/usr/bin/env python3
"""Batch official expert-only scene receipts for an independent evaluator.

Use 'template' for the private schedule.json format. Place it (mode 0600) in
an evaluator-owned, unsynced directory (0700) outside the source checkout.
Relative source paths are resolved against that directory. 'run' resumes the
ordered schedule. 'status' prints aggregate journal counters. 'lock' delegates
to split_manifest.py only after every target is complete and re-audited.
Use the simulator Python for 'run', or pass --worker-python.

All seeds, reports, render temporaries, simulator output and audit logs stay
private. Python source template placeholders and aggregate counts are shareable.
Filesystem permissions do not isolate processes operating as the same UID.
"""

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import signal
import stat
import subprocess
import sys
import tempfile
import traceback
from types import SimpleNamespace
from unittest.mock import patch

import split_manifest as splits
from summarize import DEFAULT_CATALOG, INPUT_HASH_KEYS, digest_json, is_sha256, official_tasks, read_object, require


HERE = Path(__file__).resolve()
SCHEDULE = "wsp-private-preflight-schedule-v1"
STATE = "wsp-private-preflight-journal-v1"
SCOPING = "Owner-only local custody; other processes running as the same UID can access these files."
KNOWN_DEVELOPMENT_WINDOWS = (("click_alarmclock", 32), ("open_microwave", 33))


def template():
    return {
        "schema": SCHEDULE, "study_id": None, "expected_total": None,
        "setting": "demo_randomized", "instruction_type": "unseen", "development_may_reuse_observed": False,
        "lingbot_root": None, "robotwin_root": None, "texture_receipt": None,
        "observed_roots": [], "observed_registries": [], "prior_private_manifests": [],
        "observed_windows": [],
        "groups": [{"role": role, "task": None, "run_seed": None, "first_offset": 0,
                    "target": None, "candidate_budget": None} for role in splits.ROLES],
    }


def private_path(path, directory=False):
    st = path.lstat()
    require(st.st_uid == os.geteuid() and st.st_mode & 0o077 == 0 and
            (stat.S_ISDIR(st.st_mode) if directory else stat.S_ISREG(st.st_mode)), "private custody check failed")
    return path


def private_folder(path):
    path.mkdir(mode=0o700, exist_ok=True)
    return private_path(path, True)


def read_private(path):
    return read_object(private_path(path))


def write_state(path, state):
    fd, name = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as out:
            json.dump(state, out, ensure_ascii=False, allow_nan=False)
            out.flush()
            os.fsync(out.fileno())
        os.replace(name, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        Path(name).unlink(missing_ok=True)


@contextmanager
def exclusive(root):
    fd = os.open(root/"collector.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        private_path(root/"collector.lock")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield fd
    finally:
        os.close(fd)


def as_path(root, value):
    require(isinstance(value, str) and value.strip(), "invalid evaluator path")
    return (root / value).resolve()


def load_spec(root, tasks):
    spec = read_private(root/"schedule.json")
    require(spec.get("schema") == SCHEDULE and splits.slug(spec.get("study_id")), "invalid private schedule")
    require(spec["setting"] in {"demo_clean", "demo_randomized"} and spec["instruction_type"] in {"seen","unseen"},
            "unsupported condition")
    groups = spec["groups"]
    require(isinstance(groups, list) and groups and {g["role"] for g in groups} == set(splits.ROLES),
            "all four roles require a collection group")
    windows, intervals = {}, defaultdict(list)
    for g in groups:
        role, task, window = g["role"], g["task"], g["run_seed"]
        target, budget, offset = g["target"], g["candidate_budget"], g["first_offset"]
        require(task in tasks and splits.integer(window, 0, splits.MAX_RUN_SEED)
                and splits.integer(target, 1, 100) and splits.integer(offset, 0, splits.WINDOW_SIZE-1)
                and splits.integer(budget, target, splits.WINDOW_SIZE-offset), "invalid task, target or candidate budget")
        require((window+1)*splits.WINDOW_SIZE + offset+budget-1 <= 2**32-1, "candidate interval overflow")
        require(windows.setdefault(window,role) == role, "roles must use disjoint seed windows")
        previous = intervals[task,window]
        require(all(offset+budget <= a or b <= offset for a,b in previous), "overlapping candidate intervals")
        previous.append((offset,offset+budget))
    require(type(spec["expected_total"]) is int and sum(g["target"] for g in groups) == spec["expected_total"],
            "expected total differs from per-group targets")
    require(type(spec.get("development_may_reuse_observed",False)) is bool, "invalid development reuse setting")
    for key in ("observed_roots","observed_registries","prior_private_manifests","observed_windows"):
        require(isinstance(spec.get(key,[]),list), "invalid exposure inventory")
    require(any(spec.get(k) for k in ("observed_roots","observed_registries","prior_private_manifests","observed_windows")),
            "provide the observed runs, registries, prior manifests or explicit observed windows")
    return spec


def exposure(root, spec, tasks):
    roots, registries, priors = ([as_path(root,p) for p in spec.get(k,[])] for k in
                                 ("observed_roots","observed_registries","prior_private_manifests"))
    declared = {(task,seed) for task,seed in KNOWN_DEVELOPMENT_WINDOWS if task in tasks}
    for e in spec.get("observed_windows",[]):
        require(e["task"] in tasks and splits.integer(e["run_seed"],0,splits.MAX_RUN_SEED), "invalid observed window")
        declared.add((e["task"],e["run_seed"]))
    derived = {"schema":splits.OBSERVED, "scenes":[],
               "reserved_run_seeds":[{"task":t,"run_seed":w} for t,w in sorted(declared)]}
    path = root/"declared-observations.json"
    if path.exists():
        require(read_private(path) == derived, "declared observed windows changed")
    else:
        splits.write_exclusive(path, derived)
    registries.append(path)
    observed = splits.observed_registry(roots, registries, priors, tasks)
    for g in spec["groups"]:
        if g["role"] != "development" or not spec.get("development_may_reuse_observed",False):
            require((g["task"],g["run_seed"]) not in observed[0], "planned group overlaps an observed window")
    options = [arg for flag,paths in (("--observed-root",roots),("--observed-registry",registries),("--prior-private",priors))
               for p in paths for arg in (flag,str(p))]
    return observed, options


def empty_state(spec):
    return {"schema":STATE, "schedule_sha256":digest_json(spec), "groups":[[] for _ in spec["groups"]], "infra":[]}


def restore(root, spec):
    path = root/"journal.json"
    state = read_private(path) if path.exists() else empty_state(spec)
    require(state["schema"] == STATE and state["schedule_sha256"] == digest_json(spec)
            and len(state["groups"]) == len(spec["groups"]), "private schedule differs from its journal")
    return state


def candidate_paths(root, group, ordinal):
    stem = f"g{group:03d}-c{ordinal:06d}"
    return root/"receipts"/(stem+".json"), root/"rejections"/(stem+".json")


class OfficialRejection(BaseException):
    """Stop before the official loop starts its next candidate's simulator."""


class InvalidTransition(BaseException):
    """Bypass the evaluator's broad exception handler on bookkeeping failures."""


def one_candidate(base, requested, rejected):
    class SingleCandidate(base):
        def setup_demo(self, now_ep_num, seed, **kwargs):
            if seed != requested:
                if seed != requested+1 or self.seed != requested or self.directory is not None:
                    raise InvalidTransition("unexpected evaluator seed transition")
                try:
                    splits.write_exclusive(rejected, {"requested_seed":requested, "expert_rejected":True,
                        "reason":self.rejected_reason or "expert_plan_or_success_check"})
                except OSError as error:
                    raise InvalidTransition("private rejection receipt could not be committed") from error
                raise OfficialRejection()
            return super().setup_demo(now_ep_num=now_ep_num, seed=seed, **kwargs)
    return SingleCandidate


def worker(job):
    # In a separate simulator process. No seed is placed in its command line.
    import precheck_scene as precheck
    cli = SimpleNamespace(task=job["task"], tasks=[job["task"]], seed=splits.window(job["seed"]),
        requested_seed=job["seed"], episode_index=job["index"], episodes=100, inference_timeout=180,
        setting=job["setting"], instruction_type=job["instruction_type"], lingbot_root=Path(job["lingbot_root"]),
        robotwin_root=Path(job["robotwin_root"]), texture_receipt=Path(job["texture_receipt"]), output=Path(job["receipt"]))
    factory = precheck.paired.paired_env_class
    try:
        with patch.object(precheck.paired,"paired_env_class",
                          lambda ref: one_candidate(factory(ref), job["seed"], Path(job["rejected"]))):
            precheck.precheck(cli)
    except OfficialRejection:
        return 0
    except InvalidTransition as error:
        raise RuntimeError("invalid official candidate transition") from error
    return 0


def launch(job, root, args, lock_fd):
    fd, name = tempfile.mkstemp(prefix="attempt-",suffix=".log",dir=root/"logs")
    with os.fdopen(fd,"wb") as log:
        env = {**os.environ,"TMPDIR":str(root/"temporary"),"PYTHONHASHSEED":"0","PYTHONDONTWRITEBYTECODE":"1"}
        # Keep the venv executable path, since resolving its symlink drops the simulator site-packages.
        proc = subprocess.Popen([str(args.worker_python.absolute()),"-B",str(HERE),"_worker"], stdin=subprocess.PIPE,
              stdout=log, stderr=subprocess.STDOUT, cwd=root, env=env, start_new_session=True, pass_fds=(lock_fd,))
        try:
            proc.communicate(json.dumps(job).encode(), timeout=args.timeout)
        except (subprocess.TimeoutExpired,KeyboardInterrupt) as exc:
            try:
                os.killpg(proc.pid,signal.SIGTERM)
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGKILL)
                proc.wait()
            except ProcessLookupError:
                pass
            if isinstance(exc,KeyboardInterrupt):
                raise
            return "timeout",Path(name).name
        return ("returned" if proc.returncode == 0 else "worker_failure"),Path(name).name


def validate_accepted(path, task, seed, episode_index, spec, tasks):
    r = read_private(path)
    p = r["protocol"]
    scene = splits.normalize_scene(r, tasks)
    require(r["schema"] == splits.SCENE and r["expert_accepted"] is True
            and all(type(r[k]) is int and r[k] == 0 for k in ("policy_calls","policy_actions"))
            and r["offline_reset_hook_calls"] == 1 and r["expert_rejections"] == [], "unverified one-candidate preflight")
    require(scene["task"] == task and scene["requested_seed"] == scene["actual_seed"] == seed
            and p["setup_episode_index"] == episode_index and p["run_seed"] == splits.window(seed)
            and p["offline_policy_request"] is True and r["protocol_sha256"] == digest_json(p)
            and r["condition"] == splits.condition_from_run(p) and r["condition"]["setting"] == spec["setting"]
            and r["condition"]["instruction_type"] == spec["instruction_type"], "scene identity or setup mismatch")
    hashes = r["initial_input_sha256"]
    require(set(hashes) == INPUT_HASH_KEYS and all(is_sha256(v) for v in hashes.values())
            and scene["fingerprints"]["initial_head_rgb_sha256"] == hashes["observation.images.cam_high"]
            and scene["fingerprints"]["initial_observation_sha256"] == digest_json(hashes)
            and r["first_chunk_flow_seed"] == splits.derived_seed("flow",task,seed,0)
            and is_sha256(r["instruction_sha256"]), "initial request provenance mismatch")
    return scene


def reserved_roles(spec):
    return splits.ROLES[1:] if spec.get("development_may_reuse_observed",False) else splits.ROLES


def current_plan(root, spec, state, observed, tasks):
    result = {"schema":splits.PLAN,"study_id":spec["study_id"],"splits":{}}
    normalized = {}
    selected = set()
    for role in splits.ROLES:
        groups = [(i,g) for i,g in enumerate(spec["groups"]) if g["role"] == role]
        seeds = sorted({g["run_seed"] for _,g in groups})
        receipts, scenes = [], []
        for i,g in groups:
            accepted = 0
            require(len(state["groups"][i]) <= g["candidate_budget"], "journal exceeds candidate budget")
            for ordinal, decision in enumerate(state["groups"][i]):
                path,rejection = candidate_paths(root,i,ordinal)
                seed = (g["run_seed"]+1)*splits.WINDOW_SIZE + g["first_offset"]+ordinal
                if decision["status"] == "expert_rejected":
                    require(not path.exists() and read_private(rejection)["requested_seed"] == seed
                            and splits.file_digest(rejection) == decision["receipt_sha256"], "rejection evidence changed")
                    continue
                require(decision["status"] in {"accepted","excluded_duplicate"} and not rejection.exists()
                        and splits.file_digest(path) == decision["receipt_sha256"], "committed receipt changed")
                scene = validate_accepted(path,g["task"],seed,accepted,spec,tasks)
                if decision["status"] == "excluded_duplicate":
                    continue
                receipts.append(str(path.relative_to(root)))
                scenes.append(scene)
                selected.update(splits.leak_keys(scene))
                accepted += 1
            require(accepted <= g["target"], "journal exceeds target")
        result["splits"][role] = {"run_seeds":seeds,"accepted_scene_receipts":receipts}
        normalized[role] = {"run_seeds":seeds,"scenes":scenes}
    splits.audit_splits(normalized,observed,check_roles=reserved_roles(spec))
    return result,selected


def summary(spec, state, root):
    totals = {role:Counter() for role in splits.ROLES}
    exhausted = False
    for g,entries in zip(spec["groups"],state["groups"]):
        counts = Counter(x["status"] for x in entries)
        rec = totals[g["role"]]
        rec.update(target=g["target"],candidate_budget=g["candidate_budget"],decided_candidates=len(entries))
        rec.update(counts)
        exhausted |= len(entries) >= g["candidate_budget"] and counts["accepted"] < g["target"]
    complete = all(x.get("accepted",0) == x["target"] for x in totals.values())
    return {"schema":"wsp-preflight-aggregate-v1","target":spec["expected_total"],"roles":totals,
            "candidate_budget":sum(g["candidate_budget"] for g in spec["groups"]),
            "decided_candidates":sum(len(r) for r in state["groups"]),
            "accepted":sum(x["accepted"] for x in totals.values()),"infra_attempts":len(state["infra"]),
            "candidate_budget_exhausted":bool(exhausted),"targets_complete":complete,
            "plan_ready":(root/"plan.json").exists() and complete,"custody":SCOPING}


def process(root, spec, state, tasks, observed, args, lock_fd, runner=launch):
    _,selected = current_plan(root,spec,state,observed,tasks)
    used = 0
    for i,g in enumerate(spec["groups"]):
        entries = state["groups"][i]
        accepted = sum(x["status"] == "accepted" for x in entries)
        while accepted < g["target"] and len(entries) < g["candidate_budget"]:
            ordinal = len(entries)
            seed = (g["run_seed"]+1)*splits.WINDOW_SIZE + g["first_offset"]+ordinal
            receipt,rejection = candidate_paths(root,i,ordinal)
            result = "adopted"
            attempt = None
            if not (receipt.exists() or rejection.exists()):
                if args.max_candidates is not None and used >= args.max_candidates:
                    return "batch_limit"
                used += 1
                simroot = as_path(root,spec["robotwin_root"])
                job = {"task":g["task"],"seed":seed,"index":accepted,"setting":spec["setting"],
                       "instruction_type":spec["instruction_type"],"lingbot_root":str(as_path(root,spec["lingbot_root"])),
                       "robotwin_root":str(simroot),"texture_receipt":str(as_path(root,spec["texture_receipt"])
                           if spec.get("texture_receipt") else simroot.parent/"failure_atlas/official_randomized_textures.json"),
                       "receipt":str(receipt),"rejected":str(rejection)}
                try:
                    result,attempt = runner(job,root,args,lock_fd)
                except (OSError,ValueError) as exc:
                    result = type(exc).__name__
            require(not (receipt.exists() and rejection.exists()), "conflicting candidate evidence")
            if result not in {"returned","adopted"} and (receipt.exists() or rejection.exists()):
                state["infra"].append({"group":i,"ordinal":ordinal,"event":result,"private_log":attempt,
                                       "committed_evidence_retained":True,"utc":splits.timestamp()})
            if receipt.exists():
                scene = validate_accepted(receipt,g["task"],seed,accepted,spec,tasks)
                keys = set(splits.leak_keys(scene))
                if keys & selected or (g["role"] in reserved_roles(spec) and keys & observed[1]):
                    decision = {"status":"excluded_duplicate","receipt_sha256":splits.file_digest(receipt)}
                else:
                    decision = {"status":"accepted","receipt_sha256":splits.file_digest(receipt)}
                    selected.update(keys)
                    accepted += 1
            elif rejection.exists():
                reason = read_private(rejection)
                require(reason["expert_rejected"] is True and reason["requested_seed"] == seed
                        and isinstance(reason["reason"],str), "invalid expert rejection receipt")
                decision = {"status":"expert_rejected","receipt_sha256":splits.file_digest(rejection)}
            else:
                state["infra"].append({"group":i,"ordinal":ordinal,"event":result,"private_log":attempt,"utc":splits.timestamp()})
                write_state(root/"journal.json",state)
                return "infrastructure_retry_same_candidate"
            entries.append(decision)
            write_state(root/"journal.json",state)
    if not summary(spec,state,root)["targets_complete"]:
        return "candidate_budget_exhausted"
    # A running original sweep or another evaluator may have added exposures
    # since this invocation started. Recheck at both publication and locking.
    latest,_ = exposure(root,spec,tasks)
    plan,_ = current_plan(root,spec,state,latest,tasks)
    target = root/"plan.json"
    if target.exists():
        require(read_private(target) == plan, "existing plan differs")
    else:
        splits.write_exclusive(target,plan)
    return "ready_for_lock"


def run(args, runner=launch):
    root = private_path(args.private_dir.absolute(),True).resolve()
    require(not root.is_relative_to(HERE.parents[2]), "use a private evaluator directory outside the source tree")
    tasks = set(official_tasks(args.catalog))
    spec = load_spec(root,tasks)
    if args.command == "status":
        return {**summary(spec,restore(root,spec),root), "status":"journal_status"},0
    with exclusive(root) as fd:
        for name in ("receipts","rejections","logs","temporary"):
            private_folder(root/name)
        state = restore(root,spec)
        if not (root/"journal.json").exists():
            write_state(root/"journal.json",state)
        observed,options = exposure(root,spec,tasks)
        if args.command == "run":
            status = process(root,spec,state,tasks,observed,args,fd,runner)
            result = {**summary(spec,state,root),"status":status}
            return result, (3 if status == "infrastructure_retry_same_candidate" else 4 if status == "candidate_budget_exhausted" else 0)
        require(summary(spec,state,root)["targets_complete"], "incomplete batch cannot be locked")
        plan,_ = current_plan(root,spec,state,observed,tasks)
        require(read_private(root/"plan.json") == plan, "ready plan missing or inconsistent")
        _,parsed = splits.load_plan(root/"plan.json",tasks)
        splits.audit_splits(parsed,observed,check_roles=reserved_roles(spec))
        cmd = [sys.executable,"-B",str(HERE.with_name("split_manifest.py")),"--catalog",str(args.catalog.resolve()),
               "lock","--plan",str(root/"plan.json"),"--private",str(root/"private-manifest.json"),
               "--public",str(root/"public-commitment.json"),*options]
        log_fd,_ = tempfile.mkstemp(prefix="lock-", suffix=".log", dir=root/"logs")
        with os.fdopen(log_fd,"wb") as log:
            done = subprocess.run(cmd, cwd=root, stdout=log, stderr=subprocess.STDOUT,check=False)
        require(done.returncode == 0, "independent split locker failed")
        _,public = splits.read_locked(root/"private-manifest.json",root/"public-commitment.json")
        return {**summary(spec,state,root),"status":"locked","commitment_sha256":public["commitment_sha256"]},0


def self_test(catalog):
    """Temporary behavioral fixtures only. Never import the simulator adapter."""
    class Crash(BaseException):
        pass

    class StubEnv:
        def setup_demo(self, now_ep_num, seed, **_):
            self.seed = seed
            self.directory = None
            self.rejected_reason = "fixture expert rejection"

    def reject(job):
        env = one_candidate(StubEnv,job["seed"],Path(job["rejected"]))()
        env.setup_demo(0,job["seed"])
        try:
            env.setup_demo(0,job["seed"]+1)
        except OfficialRejection:
            return
        raise AssertionError("second fixture candidate entered the simulator")

    def accept(job, visual_key):
        condition = {"setting":job["setting"],"instruction_type":job["instruction_type"],
                     "robotwin_revision":"a"*40,"task_config_sha256":"b"*64}
        p = {"task_setting":job["setting"], "instruction_type":job["instruction_type"], "robotwin_git":"a"*40,
             "robotwin_file_sha256":{f"task_config/{job['setting']}.yml":"b"*64}, "setup_episode_index":job["index"],
             "run_seed":splits.window(job["seed"]), "offline_policy_request":True}
        hashes = {k:digest_json(["fixture",visual_key,k]) for k in INPUT_HASH_KEYS}
        splits.write_exclusive(Path(job["receipt"]), {"schema":splits.SCENE, "synthetic_fixture":True,
            "expert_accepted":True,"policy_calls":0,"policy_actions":0,"offline_reset_hook_calls":1,"expert_rejections":[],
            "initial_input_sha256":hashes,"instruction_sha256":digest_json(["fixture"]),
            "first_chunk_flow_seed":splits.derived_seed("flow",job["task"],job["seed"],0),
            "requested_seed":job["seed"],"actual_seed":job["seed"],"task":job["task"],"condition":condition,
            "fingerprints":{"initial_head_rgb_sha256":hashes["observation.images.cam_high"],
                            "initial_observation_sha256":digest_json(hashes)},"protocol":p,"protocol_sha256":digest_json(p)})

    with tempfile.TemporaryDirectory(prefix="wsp-fixture-only-") as temp:
        parent = Path(temp)
        root = private_folder(parent/"case")
        spec = template()
        spec.update(study_id="synthetic-collector-fixture",expected_total=4,lingbot_root="fake",robotwin_root="fake",
                    observed_windows=[{"task":"click_bell","run_seed":123}])
        for i,g in enumerate(spec["groups"]):
            g.update(task="click_bell",run_seed=15000+i,target=1,candidate_budget=3)
        splits.write_exclusive(root/"schedule.json",spec)
        args = SimpleNamespace(command="run",private_dir=root,catalog=catalog,max_candidates=1,
                               worker_python=Path(sys.executable),timeout=15)
        visits = Counter()
        dev_first = (spec["groups"][0]["run_seed"]+1)*splits.WINDOW_SIZE
        val_first = (spec["groups"][1]["run_seed"]+1)*splits.WINDOW_SIZE

        def fixture(job,*_):
            seed = job["seed"]
            visits[seed] += 1
            if seed == dev_first:
                reject(job)
            elif seed == dev_first+1:
                if visits[seed] == 1:
                    return "fixture_infrastructure",None
                accept(job,"shared")
                raise Crash()  # accepted receipt durable, journal write interrupted
            else:
                accept(job,"shared" if seed == val_first else str(seed))
            return "returned",None

        result,_ = run(args,fixture)
        assert result["roles"]["development"]["expert_rejected"] == 1 and not result["plan_ready"]
        args.command = "lock"
        try:
            run(args,fixture)
        except ValueError:
            pass
        else:
            raise AssertionError("partial schedule was locked")
        assert not (root/"private-manifest.json").exists()
        args.command = "run"
        result,code = run(args,fixture)
        assert code == 3 and result["infra_attempts"] == 1 and result["roles"]["development"]["decided_candidates"] == 1
        try:
            run(args,fixture)
        except Crash:
            pass
        else:
            raise AssertionError("fixture failed to interrupt between receipt and journal")
        args.max_candidates = None
        result,code = run(args,fixture)
        assert code == 0 and result["accepted"] == 4 and result["plan_ready"]
        assert result["roles"]["validation"]["excluded_duplicate"] == 1 and visits[dev_first+1] == 2
        with (parent/"fixture-interpreter").open("x",encoding="utf-8") as shim:
            shim.write(f"#!{sys.executable}\n" + """import json, os, sys, tempfile, time
from pathlib import Path
job = json.load(sys.stdin)
assert str(job["seed"]) not in " ".join(sys.argv)
assert Path(tempfile.gettempdir()).resolve() == (Path.cwd() / "temporary").resolve()
print("private fixture " + str(job["seed"]), flush=True)
os.write(2, b"private native stderr")
if job.get("timeout"):
    time.sleep(30)
""")
        shim_path = parent/"fixture-interpreter"
        shim_path.chmod(0o700)
        shell_args = SimpleNamespace(worker_python=shim_path,timeout=2)
        with exclusive(root) as lock_fd:
            probe = {"seed":dev_first,"synthetic_fixture":True}
            status,log = launch(probe,root,shell_args,lock_fd)
            assert status == "returned" and "private native stderr" in private_path(root/"logs"/log).read_text()
            assert str(dev_first) in (root/"logs"/log).read_text() and str(dev_first) not in log
            status,_ = launch({**probe,"timeout":True},root,shell_args,lock_fd)
            assert status == "timeout"
        args.command = "lock"
        locked,code = run(args,fixture)
        assert code == 0 and locked["status"] == "locked" and len(locked["commitment_sha256"]) == 64
        assert run(args,fixture)[0] == locked
        public_text = json.dumps([result,locked])
        assert all(str(seed) not in public_text for seed in visits)
        assert str(root) not in public_text and "fingerprints" not in public_text
        assert all(not (p.stat().st_mode & 0o077) for p in root.rglob("*") if p.name != "public-commitment.json")

        exhausted = private_folder(parent/"exhausted")
        for g in spec["groups"]:
            g["candidate_budget"] = 1
        splits.write_exclusive(exhausted/"schedule.json",spec)
        args.private_dir, args.command = exhausted, "run"
        def always_reject(job,*_):
            reject(job)
            return "returned",None
        res,code = run(args,always_reject)
        assert code == 4 and res["accepted"] == 0 and not res["plan_ready"] and not (exhausted/"plan.json").exists()
        spec["observed_windows"].append({"task":"click_bell","run_seed":spec["groups"][2]["run_seed"]})
        conflict = private_folder(parent/"conflict")
        splits.write_exclusive(conflict/"schedule.json",spec)
        args.private_dir = conflict
        try:
            run(args,always_reject)
        except ValueError:
            pass
        else:
            raise AssertionError("observed window admitted for held-out preflights")
    return {"status":"fixture_checks_passed","real_simulation":False,"real_study_receipts":0,
            "covered":["expert rejection","per-candidate cap","infra retry","interrupted commit adoption",
                       "cross-role fingerprint duplicate","budget exhaustion","observed-window rejection",
                       "private native subprocess streams and temporary root","worker timeout",
                       "private file modes","aggregate-only output","complete official-format lock"]}


def main():
    os.umask(0o077)
    if sys.argv[1:] == ["_worker"]:
        stdout,stderr = os.fstat(1),os.fstat(2)
        if (not stat.S_ISREG(stdout.st_mode) or stdout.st_uid != os.geteuid() or stdout.st_mode & 0o077 or
                (stdout.st_dev,stdout.st_ino) != (stderr.st_dev,stderr.st_ino)):
            return 1
        try:
            return worker(json.load(sys.stdin))
        except Exception:
            traceback.print_exc()  # The parent binds both OS streams to a private log.
            return 1
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command",choices=("template","run","status","lock","self-test"))
    ap.add_argument("--private-dir",type=Path)
    ap.add_argument("--catalog",type=Path,default=DEFAULT_CATALOG)
    ap.add_argument("--worker-python",type=Path,default=Path(sys.executable))
    ap.add_argument("--timeout",type=int,default=1800,help="Seconds allowed for a single official candidate")
    ap.add_argument("--max-candidates",type=int,help="Cap worker invocations on this call")
    args = ap.parse_args()
    if args.command == "template":
        print(json.dumps(template(),indent=2))
        return 0
    if args.command == "self-test":
        print(json.dumps(self_test(args.catalog),sort_keys=True))
        return 0
    if args.private_dir is None or args.timeout <= 0 or (args.max_candidates is not None and args.max_candidates <= 0):
        ap.error("supply an evaluator private directory and positive bounds")
    try:
        output,code = run(args)
    except BlockingIOError:
        output,code = {"status":"collector_busy"},5
    except KeyboardInterrupt:
        output,code = {"status":"interrupted_resume_available"},130
    except Exception as exc:
        # File names and exception strings may contain actual seeds or private
        # role identities. Do not copy their text to the public channel.
        try:
            root = private_path(args.private_dir.absolute(),True).resolve()
            if not root.is_relative_to(HERE.parents[2]):
                fd,_ = tempfile.mkstemp(prefix="collector-error-",suffix=".log",dir=private_folder(root/"logs"))
                with os.fdopen(fd,"w",encoding="utf-8") as log:
                    traceback.print_exc(file=log)
        except OSError:
            pass
        except ValueError:
            pass
        output,code = {"status":"private_configuration_or_audit_failed","error_type":type(exc).__name__},2
    print(json.dumps(output,sort_keys=True,allow_nan=False))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
