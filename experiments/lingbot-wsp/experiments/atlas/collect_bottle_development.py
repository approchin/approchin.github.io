#!/usr/bin/env python3
"""Collect the first 16 new original-checkpoint pick_dual_bottles Development episodes.

Run on the authorized Colab runtime. --self-test uses only a temporary local
fixture; it does not start a simulator or inspect a GPU.
"""

import argparse
from collections import Counter
import datetime
import errno
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import time

from audit_capture import audit_development
from capture_bottle_phase_replays import QUERY_INDICES, reserve_lane
from resume_expert_precheck import advance
from summarize import CHECKPOINT_SHA, LINGBOT_REVISION, read_object, require, write_report


TASK = "pick_dual_bottles"
BLOCK = 34
FIRST_SEED = 100000 * (BLOCK + 1)
TARGET = 16
TAG = "fixed_dual_bottles_q2_empty_vs_hold_development"
MARKER = "bottle_development.pid"
WORKDIR = "bottle_development_run34"
DEFAULT_REPORT = "bottle_q2_analysis/bottle_q2_vision_report.json"


def stamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def append_event(path, **fields):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"utc": stamp(), **fields}, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def command_line(pid):
    directory = Path("/proc") / str(pid)
    try:
        status = (directory / "stat").read_text().rsplit(")", 1)[1].split()[0]
        return [] if status == "Z" else (directory / "cmdline").read_bytes().split(b"\0")
    except (FileNotFoundError, ProcessLookupError):
        return []


def active_marker(path, script):
    if not path.is_file():
        return False
    contents = path.read_text().strip()
    if not contents:
        return True  # Another supervisor may be publishing its marker now.
    pid = int(contents)
    require(pid > 0, f"Malformed process marker: {path}")
    suffix = ("/" + script).encode()
    return any(arg.endswith(suffix) or arg == script.encode() for arg in command_line(pid))


def observed_active(atlas):
    return any(active_marker(atlas / marker, script) for marker, script in (
        ("bottle_phase_replay.pid", "capture_bottle_phase_replays.py"),
        ("bottle_visual_probe.pid", "probe_bottle_vision.py"),
        ("bottle_observed_seed_recapture.pid", "recapture_observed_bottle_seeds.py"),
        ("bottle_targeted_visual_probe.pid", "probe_bottle_vision.py")))


def observed_shortage(atlas, report_path, probe_root=None):
    report = read_object(report_path)
    probe = probe_root or atlas / "bottle_visual_q2_tokens"
    sources = report["sources"]
    require(report["schema"] == "wsp-bottle-q2-scene-grouped-visual-contrast-v1"
            and sources["source_checkpoint_sha256"] == CHECKPOINT_SHA and sources["lingbot_commit"] == LINGBOT_REVISION,
            "Follow-up requires the original completed Q2 visual analysis")
    manifest = probe / "visual_token_manifest.json"
    audit = probe / "native_input_audit.json"
    require(sha(manifest) == sources["visual_manifest_sha256"] and sha(audit) == sources["native_audit_sha256"],
            "The observed report refers to different visual or native audit files")
    capture = read_object(audit)
    require(capture["base_sha256"] == CHECKPOINT_SHA and len(capture["episodes"]) == 16
            and 0 < capture["exact_queries"] == capture["saved_queries"], "Observed recapture is incomplete")
    scenes = report["scenes"]
    require(len(scenes) == 16 and sum(s["task"] == TASK for s in scenes.values()) == 8,
            "The full observed fixed-task cohort is required")
    vision = read_object(manifest)
    require(vision["schema"] == "wsp-bottle-original-q2-vision-v1" and vision["lingbot_revision"] == LINGBOT_REVISION,
            "Observed visual manifest is not from the frozen original")
    wanted = {key for key,s in scenes.items() if s["role"] != "no_q2"}
    artifacts = {}
    for row in vision["records"]:
        key = f"{row['task']}/{row['seed']}"
        require(row["query"] == 2 and key not in artifacts, "Duplicate or wrong-index observed vision record")
        artifacts[key] = row["sha256"]
    require(set(artifacts) == wanted and all(artifacts[k] == scenes[k]["receipt"]["vision_sha256"] for k in wanted),
            "Observed visual analysis is missing scene-level evidence")
    empty = {k for k,s in scenes.items() if s["task"] == TASK and s["role"] == "empty_failure"}
    holds = {k for k,s in scenes.items() if s["task"] == TASK and s["role"] == "successful_hold"}
    expected = {(a,b) for a in empty for b in holds
                if scenes[a]["asset_pair"] == scenes[b]["asset_pair"] and
                scenes[a]["arms"]["left"]["model_state_command"] == scenes[b]["arms"]["left"]["model_state_command"]}
    strict = [p for p in report["pairs"] if p["empty"] in empty
              and p["stratum"] == "cross_scene_same_asset_pair" and p["command_exact"]]
    require(len(strict) == len(expected) and {(p["empty"],p["hold"]) for p in strict} == expected,
            "The observed strict pair catalog is incomplete")
    # A measured negative or an undefined zero-vector is a result, not a sample shortage.
    return all(p["within_stratum_leave_scenes_out"]["status"] == "insufficient_other_disjoint_scenes"
               for p in strict)


def observed_status(atlas, report_path, probe_root=None):
    if observed_active(atlas) or (report_path is not None and not report_path.is_file()):
        return "pending_original_analysis"
    if report_path is not None and not observed_shortage(atlas, report_path, probe_root):
        return "strict_comparison_already_evaluable"
    return "ready"


def one_lane():
    schedulers = []
    for entry in Path("/proc").iterdir():
        if entry.name.isdecimal():
            args = command_line(entry.name)
            if b"--workers" in args and any(arg.endswith(b"/run_sweep.py") for arg in args):
                schedulers.append((int(entry.name), int(args[args.index(b"--workers")+1])))
    return schedulers


def wait_for_capacity(runtime, deadline):
    atlas = runtime / "failure_atlas"
    while True:
        schedulers = one_lane()
        single = not schedulers or (len(schedulers) == 1 and schedulers[0][1] == 1)
        progress = atlas / "sweep_progress.json"
        if len(schedulers) == 1 and not single and progress.is_file():
            p = read_object(progress)
            single = p.get("scheduler_pid") == schedulers[0][0] and p.get("active_worker_limit") == 1
        if single and not observed_active(atlas) and not active_marker(
                atlas / "microwave_pilot_supervisor.pid", "collect_microwave_pilot.py"):
            return
        if time.monotonic() >= deadline:
            raise TimeoutError("No verified Development lane available alongside current work")
        time.sleep(min(10., max(0., deadline-time.monotonic())))


def committed(run):
    paths = sorted((run / TASK / "rollouts").glob("*/episode.json"))
    if (run / "run.json").exists():
        p = read_object(run / "run.json")["protocol"]
        require(p["tasks"] == [TASK] and p["run_seed"] == BLOCK and p["initial_candidate_seed"] == FIRST_SEED
                and p["arm"]["variant"] == "original" and p["arm"]["model_sha256"] == CHECKPOINT_SHA
                and p["task_setting"] == "demo_randomized" and p["instruction_type"] == "unseen"
                and p["specialty_diagnostic"] == TAG and p["saved_query_indices"] == list(QUERY_INDICES),
                "Existing collection is a different protocol")
    else:
        require(not paths, "Committed episodes have no source protocol")
    rows = []
    requested = FIRST_SEED
    for index, path in enumerate(paths):
        row = read_object(path)
        seed = row["actual_seed"]
        require(row["episode_index"] == index and row["task"] == TASK and row["run_seed"] == BLOCK
                and row["requested_seed"] == requested and requested <= seed < FIRST_SEED + 100000
                and type(row["official_success"]) is bool, "Committed Development chain changed")
        rows.append({"actual_seed": seed, "official_success": row["official_success"], "episode_sha256":sha(path)})
        requested = seed + 1
    require(len(rows) <= TARGET, "Existing official commits exceed the first-batch quota")
    return rows


def capture_one(runtime, run, lock_fd):
    program = Path(__file__).with_name("capture_specialty.py")
    shell_setup = ('set -e; r=$1; shift; if [[ -f "$r/graphics.env" ]]; then source "$r/graphics.env"; fi; '
                   'export XDG_RUNTIME_DIR="$r/xdg-runtime" PYTHONHASHSEED=0 OMP_NUM_THREADS=4; '
                   'if [[ -x /usr/local/cuda-12.8/bin/nvcc ]]; then export CUDA_HOME=/usr/local/cuda-12.8; '
                   'export PATH="$CUDA_HOME/bin:$PATH"; fi; unset DISPLAY; exec "$@"')
    args = ["/bin/bash", "-c", shell_setup, "bottle-development", str(runtime), str(runtime / "sim/bin/python"),
            "-u", str(program), "--lingbot-root", str(runtime / "lingbot-vla"), "--robotwin-root", str(runtime / "RoboTwin"),
            "--output-dir", str(run), "--task", TASK, "--diagnostic-run-seed", str(BLOCK), "--diagnostic-tag", TAG,
            "--max-new", "1"]
    for index in QUERY_INDICES:
        args.extend(("--capture-chunk", str(index)))
    with (run.parent / "benchmark.log").open("ab") as log:
        return subprocess.run(args, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                              pass_fds=(lock_fd,)).returncode


def audit_commits(work, rows, auditor):
    evidence, verified = auditor(work, [TASK], BLOCK)
    observed = [(r["actual_seed"],r["official_success"],r["episode_sha256"]) for r in evidence["episodes"]]
    expected = [(r["actual_seed"],r["official_success"],r["episode_sha256"]) for r in rows]
    require(evidence["base_sha256"] == CHECKPOINT_SHA and evidence["run_seed"] == BLOCK
            and observed == expected and evidence["verified_queries"] == len(verified) > 0,
            "Full Development audit and committed cases disagree")
    write_report(evidence, work / "native_input_audit.json")
    return len(verified)


def receipt(work, rows, status, verification=0, detail=None):
    cursor_path = work / TASK / TASK / "resume.json"
    cursor = read_object(cursor_path) if cursor_path.is_file() else {}
    expected = rows[-1]["actual_seed"] + 1 if rows else FIRST_SEED
    pending = cursor.get("episode_index") == len(rows) and cursor.get("requested_seed") == expected
    result = {"schema":"wsp-bottle-development-first-batch-v1", "status":status, "updated_utc":stamp(),
              "task":TASK, "run_seed":BLOCK, "first_candidate_seed":FIRST_SEED, "first_batch_target":TARGET,
              "future_development_scope":[30,50], "official_setting":"demo_randomized", "original_sha256":CHECKPOINT_SHA,
              "saved_queries_if_issued":list(QUERY_INDICES), "committed":len(rows), "scenes":rows,
              "successes":sum(r["official_success"] for r in rows), "failures":sum(not r["official_success"] for r in rows),
              "audited_queries":verification, "complete":status == "complete", "detail":detail,
              "resume":{"next_episode_index":len(rows), "next_requested_seed":expected,
                        "effective_candidate_seed":cursor["candidate_seed"] if pending else expected,
                        "raw_cursor":str(cursor_path.relative_to(work)), "visit_log":"visits.jsonl",
                        "expert_events":f"{TASK}/stages.jsonl", "infrastructure_events":f"{TASK}/infra_errors.jsonl"}}
    write_report(result, work / "collection_receipt.json")
    return result


def archive_batch(work, audit):
    target = work.parent / "export" / "lingbot_pick_dual_bottles_development_run34_0016.tgz"
    target.parent.mkdir(exist_ok=True)
    expected = sha(audit)
    if target.is_file():
        with tarfile.open(target, "r:gz") as existing:
            saved = existing.extractfile("native_input_audit.json")
            require(saved is not None and hashlib.sha256(saved.read()).hexdigest() == expected,
                    "Existing archive differs; preserve both the run and the archive")
    else:
        with tempfile.NamedTemporaryFile(prefix=".bottle-dev34-", suffix=".part",
                                         dir=target.parent, delete=False) as temp:
            partial = Path(temp.name)
        try:
            with tarfile.open(partial, "w:gz", compresslevel=2) as packed:
                packed.add(work / TASK, arcname=TASK)
                for name in ("native_input_audit.json","collection_receipt.json","observed_gate.json","visits.jsonl","benchmark.log"):
                    if (work / name).is_file():
                        packed.add(work / name, arcname=name)
            try:
                os.link(partial, target)
            except OSError as error:
                if error.errno not in (errno.ENOSYS, errno.EOPNOTSUPP, errno.EPERM) or target.exists():
                    raise
                # Some FUSE mounts reject hardlinks. This dedicated final filename
                # has a single writer under the collection lock; rename also publishes atomically.
                os.replace(partial, target)
        finally:
            partial.unlink(missing_ok=True)
    proof_path = work / "archive_receipt.json"
    proof = {"file":target.name, "bytes":target.stat().st_size, "sha256":sha(target),
             "native_audit_sha256":expected}
    if proof_path.is_file():
        require(read_object(proof_path) == proof, "Existing archive digest changed")
    else:
        write_report(proof, proof_path)
    return target


def run_collection(runtime, work, lock_fd, wait_seconds, active_seconds, *, worker=capture_one, advance_cursor=advance,
                   auditor=audit_development, reserve=reserve_lane, capacity=wait_for_capacity):
    run = work / TASK
    rows = committed(run)
    if rows and len(rows) < TARGET:
        audit_commits(work, rows, auditor)
    if len(rows) == TARGET:
        verified = audit_commits(work, rows, auditor)
        prior_path = work / "collection_receipt.json"
        prior = read_object(prior_path) if prior_path.is_file() else {}
        if not (prior.get("complete") and prior.get("scenes") == rows and prior.get("audited_queries") == verified):
            receipt(work, rows, "complete", verified)
        return archive_batch(work, work / "native_input_audit.json")
    marker = work.parent / MARKER
    if marker.exists():
        require(marker.read_text().strip() == str(os.getpid()) or not active_marker(marker, Path(__file__).name),
                "Another Development collector owns the lane")
        marker.unlink()
    remaining_wait = wait_seconds
    spent_active = 0.
    try:
        started = time.monotonic()
        reserve(runtime, started + remaining_wait, marker_name=MARKER)
        remaining_wait = max(0., remaining_wait - (time.monotonic() - started))
        receipt(work, rows, "collecting")
        while len(rows) < TARGET:
            if spent_active >= active_seconds:
                verified = audit_commits(work, rows, auditor) if rows else 0
                receipt(work, rows, "incomplete", verified, "Active capture budget reached between episodes")
                return None
            started = time.monotonic()
            capacity(runtime, started + remaining_wait)
            remaining_wait = max(0., remaining_wait - (time.monotonic() - started))
            before = len(rows)
            started = time.monotonic()
            rc = worker(runtime, run, lock_fd)
            elapsed = time.monotonic() - started
            spent_active += elapsed
            now = committed(run)
            require(now[:before] == rows and len(now) in (before, before+1),
                    "A committed case changed or one invocation exceeded its quota")
            rows = now
            if len(rows) == before+1:
                event = "official_episode_committed"
                advanced = False
            else:
                advanced = bool(rc and (run / "run.json").is_file() and advance_cursor(run, TASK))
                event = "verified_expert_rejection_advanced" if advanced else "unresolved_attempt"
            append_event(work / "visits.jsonl", event=event, before=before, after=len(rows), returncode=rc,
                         capture_seconds=round(elapsed, 3), invocation_active_seconds=round(spent_active, 3),
                         remaining_wait_seconds=round(remaining_wait, 3),
                         last_committed_seed=rows[-1]["actual_seed"] if rows else None)
            if not advanced and (rc != 0 or len(rows) != before+1):
                verified = audit_commits(work, rows, auditor) if rows else 0
                receipt(work, rows, "incomplete", verified, "Worker ended before the next verified invocation")
                return None
            receipt(work, rows, "collecting")
        verified = audit_commits(work, rows, auditor)
        receipt(work, rows, "complete", verified)
        return archive_batch(work, work / "native_input_audit.json")
    except Exception as error:
        receipt(work, committed(run), "incomplete", detail=f"{type(error).__name__}: {error}")
        raise
    finally:
        if marker.is_file() and marker.read_text().strip() == str(os.getpid()):
            marker.unlink()


def collect(runtime, follow, wait_seconds, active_seconds, probe_root=None):
    atlas = runtime / "failure_atlas"
    require(atlas.is_dir(), "Missing existing official Colab runtime")
    work = atlas / WORKDIR
    work.mkdir(exist_ok=True)
    with (work / ".collection.lock").open("a") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("Existing Development collector remains active", flush=True)
            return 0
        existing = committed(work / TASK)
        if len(existing) < TARGET:
            report = follow
            if report is None and any((atlas / n).exists() for n in ("bottle_phase_replay.pid", "bottle_visual_probe.pid")):
                report = Path(DEFAULT_REPORT)
            if report is not None and not report.is_absolute():
                report = atlas / report
            if probe_root is not None and not probe_root.is_absolute():
                probe_root = atlas / probe_root
            gate = observed_status(atlas, report, probe_root)
            if gate != "ready":
                print(gate + ": no Development lane reserved or simulation started", flush=True)
                return 0
            if report is not None:
                proof = {"schema":"wsp-bottle-development-observed-gate-v1", "status":"strict_sample_shortage",
                         "report":str(report), "report_sha256":sha(report),
                         "probe_root":str(probe_root or atlas / "bottle_visual_q2_tokens")}
                write_report(proof, work / "observed_gate.json")
        archive = run_collection(runtime, work, lock.fileno(), wait_seconds, active_seconds)
        print("Development batch " + (str(archive) if archive else "incomplete at the preserved cursor"), flush=True)
        return 0 if archive else 1


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runtime-root", type=Path)
    cli.add_argument("--follow-observed-vision", type=Path, nargs="?", const=Path(DEFAULT_REPORT), metavar="REPORT",
                     help="Return pending until the actual Q2 report is ready; paths are relative to failure_atlas")
    cli.add_argument("--observed-vision-probe-root", type=Path,
                     help="Original Q2 token archive for the report; paths are relative to failure_atlas")
    cli.add_argument("--wait-seconds", type=int, default=3600, help="Cumulative lane-wait budget per invocation")
    cli.add_argument("--max-active-seconds", type=int, default=5400,
                     help="Capture-worker time only; finish any in-flight episode before stopping")
    cli.add_argument("--self-test", action="store_true", help="Exercise resume, quota and audit using a local fake worker")
    args = cli.parse_args()
    if args.self_test:
        if args.runtime_root or args.follow_observed_vision or args.observed_vision_probe_root:
            cli.error("Synthetic checks use only their own temporary directory")
        self_test()
        return 0
    if args.runtime_root is None or min(args.wait_seconds, args.max_active_seconds) <= 0:
        cli.error("Supply an existing --runtime-root and positive, independent wait and active budgets")
    if args.observed_vision_probe_root and not args.follow_observed_vision:
        cli.error("A visual probe directory requires a completed report")
    return collect(args.runtime_root.resolve(), args.follow_observed_vision, args.wait_seconds, args.max_active_seconds,
                   args.observed_vision_probe_root)


def self_test():
    from unittest import mock

    with tempfile.TemporaryDirectory(prefix="synthetic-bottle-collector-") as tmp:
        runtime = Path(tmp)
        work = runtime / "failure_atlas" / WORKDIR
        work.mkdir(parents=True)
        report = work.parent / DEFAULT_REPORT
        require(observed_status(work.parent, report) == "pending_original_analysis", "Missing Q2 report admitted")
        # Inspect the real invocation without executing any subprocess or querying hardware.
        with mock.patch.object(subprocess, "run") as child:
            child.return_value.returncode = 0
            capture_one(runtime, work / TASK, -1)
        invocation = child.call_args.args[0]
        require(invocation[invocation.index("--task")+1] == TASK
                and invocation[invocation.index("--diagnostic-run-seed")+1] == "34"
                and invocation[invocation.index("--max-new")+1] == "1"
                and [invocation[i+1] for i,v in enumerate(invocation) if v == "--capture-chunk"] == ["0","1","2","3"],
                "Synthetic invocation did not use the gated task, seed or Q0-Q3")
        _test_observed_gate(work.parent, report)
        clock = [0.]
        def fake_reserve(root, deadline, marker_name):
            (work.parent / marker_name).write_text(str(os.getpid()))
            clock[0] += 25.
        counts = Counter()
        def fake_worker(root, run, fd):
            clock[0] += 1.
            rows = committed(run)
            k = len(rows)
            counts[k] += 1
            p = {"tasks":[TASK], "run_seed":BLOCK, "initial_candidate_seed":FIRST_SEED,
                 "arm":{"variant":"original","model_sha256":CHECKPOINT_SHA}, "task_setting":"demo_randomized",
                 "instruction_type":"unseen", "specialty_diagnostic":TAG, "saved_query_indices":list(QUERY_INDICES)}
            run.mkdir(exist_ok=True)
            write_report({"protocol":p}, run/"run.json")
            requested = rows[-1]["actual_seed"]+1 if rows else FIRST_SEED
            if k in (2, 6) and counts[k] == 1:
                (run/TASK).mkdir(exist_ok=True)
                write_report({"episode_index":k,"requested_seed":requested,"candidate_seed":requested}, run/TASK/"resume.json")
                return 1
            actual = requested + int(k == 2)
            epdir = run/TASK/"rollouts"/f"{k:03d}_seed{actual}_synthetic"
            epdir.mkdir(parents=True)
            write_report({"episode_index":k,"actual_seed":actual,"requested_seed":requested,"run_seed":BLOCK,
                          "task":TASK,"official_success":bool(k%3)}, epdir/"episode.json")
            return 0
        def fake_advance(run, task):
            return len(committed(run)) == 2
        def fake_audit(folder, tasks, seed):
            info = committed(folder/TASK)
            verified = {(TASK,r["actual_seed"],q):None for r in info for q in QUERY_INDICES}
            return {"base_sha256":CHECKPOINT_SHA,"run_seed":BLOCK,"episodes":info,"verified_queries":len(verified)}, verified
        controls = dict(worker=fake_worker, advance_cursor=fake_advance, auditor=fake_audit, reserve=fake_reserve,
                        capacity=lambda *args:None)
        with mock.patch.object(time, "monotonic", lambda: clock[0]):
            first = run_collection(runtime,work,-1,60,20,**controls)
            interim = read_object(work/"collection_receipt.json")
            require(first is None and interim["committed"] == 6 and not interim["complete"], "Partial checkpoint lost")
            final = run_collection(runtime,work,-1,60,20,**controls)
        complete = read_object(work/"collection_receipt.json")
        require(final.is_file() and complete["complete"] and complete["committed"]==16 and complete["failures"]==6,
                "Synthetic cohort or negative outcomes changed")
        before = counts.copy()
        require(run_collection(runtime,work,-1,1,100,**controls) == final and counts == before, "Completed scenes were rerun")
        require(counts[2]==2 and counts[6]==2 and all(counts[i]==1 for i in range(16) if i not in (2,6)),
                "Synthetic retries changed other scenes")
        print(json.dumps({"status":"synthetic_collection_checks_passed","simulated_commits":16,
                          "real_episodes":0,"gpu_used":False}))


def _test_observed_gate(atlas, report):
    probe = atlas / "bottle_visual_q2_tokens"
    probe.mkdir()
    report.parent.mkdir()
    scenes, features = {}, []
    for task in (TASK, "pick_diverse_bottles"):
        for seed in range(8):
            key = f"{task}/{seed}"
            role = "empty_failure" if seed == 0 else "successful_hold"
            fingerprint = hashlib.sha256(key.encode()).hexdigest()
            scenes[key] = {"task":task, "role":role, "asset_pair":["A","B"],
                           "arms":{"left":{"model_state_command":0.}}, "receipt":{"vision_sha256":fingerprint}}
            features.append({"task":task,"seed":seed,"query":2,"sha256":fingerprint})
    manifest = probe / "visual_token_manifest.json"
    native = probe / "native_input_audit.json"
    write_report({"schema":"wsp-bottle-original-q2-vision-v1","lingbot_revision":LINGBOT_REVISION,"records":features}, manifest)
    write_report({"base_sha256":CHECKPOINT_SHA,"exact_queries":16,"saved_queries":16,"episodes":features}, native)
    records = [{"empty":f"{TASK}/0","hold":f"{TASK}/{i}","command_exact":True,
                "stratum":"cross_scene_same_asset_pair","within_stratum_leave_scenes_out":
                    {"status":"insufficient_other_disjoint_scenes"}} for i in range(1,8)]
    payload = {"schema":"wsp-bottle-q2-scene-grouped-visual-contrast-v1","sources":{
        "source_checkpoint_sha256":CHECKPOINT_SHA,"lingbot_commit":LINGBOT_REVISION,
        "visual_manifest_sha256":sha(manifest),"native_audit_sha256":sha(native)}, "scenes":scenes,"pairs":records}
    write_report(payload, report)
    require(observed_status(atlas, report) == "ready", "A complete, genuinely insufficient observed cohort was not recognized")
    records[0]["within_stratum_leave_scenes_out"]["status"] = "measured"
    write_report(payload, report)
    require(observed_status(atlas, report) == "strict_comparison_already_evaluable", "An evaluable strict fold opened a lane")


if __name__ == "__main__":
    raise SystemExit(main())
