#!/usr/bin/env python3
"""Recapture registered public Alarm Clock scenes with the official original on one L4."""

import argparse
import csv
from dataclasses import dataclass
import gzip
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import measure_alarmclock as physics
from audit_capture import derived_seed, matches_commands, replay, timeline
from prepare_randomized import CENTRAL_SHA, MANIFEST_SHA, REVISION as TEXTURE_REVISION
from summarize import DEFAULT_CATALOG, digest_json, is_sha256, official_tasks, read_object, require, run_protocol, write_report


TASK, RUN_SEED, CHUNK = "click_alarmclock", 31, replay.ACTION_STEPS
SCHEMA = "wsp-observed-alarmclock-q1-l4-recapture-v1"
URDF = "RoboTwin/assets/embodiments/aloha-agilex/urdf/arx5_description_isaac.urdf"
SCIENCE_FIELDS = ("scene_randomization", "actors", "grippers")
RAW_FILES = ("episode.json", "trajectory.jsonl", "physics.jsonl.gz", "atlas.json")


@dataclass(frozen=True)
class Anchor:
    seed: int
    folder: str
    asset: int
    side: str
    success: bool
    episode: str
    physics: str
    trajectory: str
    closed_at_q1: bool = True


ANCHORS = (
    Anchor(3200014, "009_seed3200014_d9b3b783bf5a", 3, "right", False,
           "d752d2c0519c11ccdff070d46f4056d5c47a252a4103cdd8b563b221fdf6951a",
           "0da59bb0aafb2528f6887acd113a5afc99e02d2400a94fdbfcf6f71562f27cf4",
           "5d299fa029ada0dd62f98746b385b386e5389ae2c0a4a582882161f269e730fd"),
    Anchor(3200017, "012_seed3200017_d9b3b783bf5a", 3, "right", True,
           "f17d135e569fedd6734a1a676ed9d80bdd3eb47c9d45a101b212b5817fb5657f",
           "e9aa774f0513b88ebc56fe9686ce4ff3501895bbbe1daee4b3406f9eec01196f",
           "c5ae460642fd496aa4259c81429a7d299b1ea78afad297735fbdeee413fe759c"),
    Anchor(3200004, "003_seed3200004_0ad090544a80", 3, "right", False,
           "538e27b4f6ed15d9a027a386097b9e5ac0efa27036179912e73952d1cd787b2e",
           "121c3fe0106371bfbd480b2ec425604f46a96b7c6fc228f755af8a77c743e5d5",
           "a0a8f2a75d4197845799aedf30874482021591e474dfb3940f2accc101e2b6f7"),
    Anchor(3200021, "016_seed3200021_2daafb071d1c", 3, "right", True,
           "cacce7f3889e80df09b2af67246af1a9bc4357031004c129b154b08956f5c5eb",
           "7dd14b4e88838a8760218ecccd2854711f7a5779a23f947b790e4409e136f8ac",
           "cd540cce661740da2536e1a1fecaf13fbe288898bb56658b86b266c8328f54cf"),
    Anchor(3200005, "004_seed3200005_b9856e8bb3e5", 1, "left", False,
           "253bc4a4ded2993c1b209f464aff56868072521e71a8058d244d92971f772445",
           "88db111a5f0b7841f47a5b0ce0e88af64358b4a9bcf1282f6a5881e721188d15",
           "c2a5b5bf6dcc2f1af3a9b8cff0d67f92c464ff79102a7e7ed59d877c231ae387"),
    Anchor(3200026, "020_seed3200026_09fad6869d10", 1, "left", True,
           "6701839de7db5bf1aa18aede1b495059755b4046b2c5ed9f93af24be859a10bf",
           "793de0ef4e38316bd06caafeb6d5380118806cb9ef822d7554e9b0215d6f4f62",
           "aacf145d0449ed3c081fc01bdcff7963a5301a8ac73eb2c5fdb8130a691d0719"),
)

LIFT_RECOVERY = (
    Anchor(3200010, "006_seed3200010_d9b3b783bf5a", 3, "left", True,
           "cdb05d80d6191335a676435b1dcd40c40b018639924b335ca4a4d8f56c51d011",
           "fbcda493eec56a47f5d702328d86d61abaee8d78604520c29ae0f871a14ba524",
           "4da5ee91175812fdb2bed9fdb405b4dda88e667a300b51f41480338f78bdedb5",
           closed_at_q1=False),
    Anchor(3200003, "002_seed3200003_0ad090544a80", 3, "left", False,
           "2f035e0fca086073f31f66fd5430af1d6e6aef045a7287944b188dcb51fa0a9c",
           "922a5d5bcb8dafaec58cdb78a96bd5c380731d9e3ff37f963fef2dfd37de1281",
           "192f60d3b8a2a0321ee5e89e4ee9e3633d0efc053e5625179de3e78cca5875ee"),
)

PANELS = {"closed-precontact": ANCHORS, "lift-recovery": LIFT_RECOVERY}


def read_motion(folder, arms, parent_hashes=None):
    raw = {name: (folder / name).read_bytes() for name in RAW_FILES}
    hashes = {name: physics.digest(data) for name, data in raw.items()}
    if parent_hashes is not None:
        require([hashes[name] for name in RAW_FILES[:3]] == parent_hashes, f"Pinned parent bytes differ for {folder.name}")
    episode = json.loads(raw["episode.json"])
    initial, *samples = map(json.loads, gzip.decompress(raw["physics.jsonl.gz"]).splitlines())
    measured = {"q1": None, "window": None, "anchor": None, "eligible": False, "exclusions": []}
    physics.analyze(measured, raw, arms)
    require(measured.get("contacts") is not None, f"Incomplete or mismatched physical measurements in {folder}")
    physics_ref = initial["state"]
    queries, actions = timeline(folder / "episode.json")
    seed = episode["actual_seed"]
    require(list(queries) == list(range(episode["policy_queries"])) and list(actions) == list(range(episode["timesteps"])),
            "Missing a recorded original query or action")
    for k, row in queries.items():
        noise = row["noise"]
        require(noise["shape"] == [1, CHUNK, 75] and noise["dtype"] == "torch.bfloat16" and is_sha256(noise["sha256"])
                and noise["seed"] == derived_seed("flow", TASK, seed, k), "Invalid original BF16 flow-noise receipt")
    if episode["timesteps"] > 56 and 1 in queries:
        side = measured["side"]
        arm = arms[side]
        cols = slice(0, 6) if side == "left" else slice(7, 13)
        steps = (50, 55, 56)
        fk_z = [1000 * (arm.forward(actions[t][cols])[0] @ arm.tcp_offset)[2, 3] for t in steps]
        real_z = [1000 * samples[t]["state"]["tcp_world"][side][2] for t in steps]
        measured["mean_t55_t56_z_from_t50_mm"] = {"command_fk": float(np.mean(fk_z[1:]) - fk_z[0]),
                                                  "measured_tcp": float(np.mean(real_z[1:]) - real_z[0])}
    return episode, physics_ref, measured, queries, actions, hashes


def read_sources(root, arms, anchors=ANCHORS):
    root = root.resolve(strict=True)
    require(root.name == TASK, "The source must be the public observed click_alarmclock task directory")
    protocol, _, _ = run_protocol(root, set(official_tasks(DEFAULT_CATALOG)))
    require(protocol["tasks"] == [TASK] and protocol["run_seed"] == RUN_SEED
            and protocol["atlas_purpose"] == "baseline" and protocol["randomized_texture_manifest_sha256"] == MANIFEST_SHA,
            "Expected the official observed Alarm Clock Atlas run")
    with (root / "stages.jsonl").open(encoding="utf-8") as stream:
        servers = {row["attempt_id"]: row["metadata"] for line in stream
                   if (row := json.loads(line))["event"] == "policy_connected" and row["task"] == TASK}
    sources = {}
    for pin in anchors:
        folder = (root / TASK / "rollouts" / pin.folder).resolve(strict=True)
        require(folder.is_relative_to(root), "Parent evidence path left the public Atlas source")
        motion = read_motion(folder, arms, [pin.episode, pin.trajectory, pin.physics])
        episode, _, measured, _, _, _ = motion
        physics.check_protocol(protocol, episode)
        server = servers[episode["attempt_id"]]
        phase = measured["q1"]
        require(episode["actual_seed"] == pin.seed and episode["official_success"] is pin.success
                and episode["scene_parameters"] == {"{A}": f"046_alarm-clock/base{pin.asset}", "{a}": pin.side}
                and phase and phase["physically_closed_at_input"] is pin.closed_at_q1
                and not phase["earlier_alarm_contact"]
                and (measured["contacts"]["first_sampled_alarm_contact"] is not None) is pin.success
                and all(server.get(k) == v for k, v in protocol["arm"].items())
                and server["lingbot_commit"] == replay.LINGBOT_REVISION and server["policy_precision"] == "bfloat16"
                and server["gpu_uuid"] and ("L4" if pin.seed == 3200026 else "A100") in server["gpu_name"],
                f"Archived scene, original outcome, physics or policy receipt differs for seed {pin.seed}")
        sources[pin.seed] = (motion, server)
    return protocol, sources


def geometry_change(before, after, side):
    def pose_delta(old, new):
        old_matrix, new_matrix = (physics.fk.measured_pose(pose) for pose in (old, new))
        return {"translation_xyz_mm": ((new_matrix[:3, 3] - old_matrix[:3, 3]) * 1000).tolist(),
                "rotation_degrees": float(np.rad2deg(physics.fk.rotation_error(old_matrix[:3, :3], new_matrix[:3, :3])))}

    old_button, new_button = (np.asarray(x["task_reference"]["center_world_m"]) for x in (before, after))
    return {"button_center_xyz_mm": ((new_button - old_button) * 1000).tolist(),
            "initial_clock": pose_delta(before["state"]["objects"]["alarm"]["pose"], after["state"]["objects"]["alarm"]["pose"]),
            "initial_active_wrist": pose_delta(before["state"]["tcp_world"][side], after["state"]["tcp_world"][side])}


def check_scene(before, after):
    require(not after.get("missing") and all(before[k] == after.get(k) for k in SCIENCE_FIELDS)
            and set(before["scene_rigid_entities"]) == set(after["scene_rigid_entities"])
            and all(before["task_reference"][k] == after["task_reference"][k]
                    for k in ("kind", "actor", "contact_point_id", "half_widths_m", "closed_command_side")),
            "The native expert-accepted reset differs in randomized settings, actor membership or official press reference")


def capture(args, ref, original_protocol, motion, folder, expected_server, trial):
    episode, initial, _, source_queries, _, hashes = motion
    seed, prompt = episode["actual_seed"], episode["instruction"]
    cli = SimpleNamespace(lingbot_root=args.runtime_root / "lingbot-vla", robotwin_root=args.runtime_root / "RoboTwin",
                          tasks=[TASK], seed=RUN_SEED, episodes=100, setting=episode["setting"],
                          instruction_type=episode["instruction_type"], checkpoint_revision=ref.CHECKPOINT_REVISION,
                          port=args.port, host="127.0.0.1", connect_timeout=120, inference_timeout=180, output_dir=folder)
    live = ref.run_protocol(cli)
    require(all(original_protocol.get(k) == v for k, v in live.items()), "The replay differs from the pinned official protocol")
    cli.episodes = 1
    folder.mkdir(parents=True)
    protocol = {**live, "arm": trial.paired.artifact_identity("original", replay.SOURCE_SHA), "episodes_per_task": 1,
                "initial_candidate_seed": seed, "base_sha256": replay.SOURCE_SHA,
                "evaluation_purpose": "public_observed_alarmclock_diagnostic", "specialty_diagnostic": SCHEMA,
                "source_parent_sha256": hashes, "saved_query_indices": [0, 1]}
    journal = ref.Journal(cli, protocol)
    gate = {"schema": SCHEMA, "task": TASK, "actual_seed": seed, "setup_episode_index": episode["episode_index"],
            "initial_input_sha256": None, "first_chunk_flow_seed": source_queries[0]["noise"]["seed"],
            "instruction_sha256": physics.digest(prompt.encode()), "source_episode_sha256": hashes["episode.json"],
            "variant": "original", "model_sha256": replay.SOURCE_SHA}
    factory = trial.locked.locked_env_class

    def exact_scene(reference, expected):
        class ArchivedPrompt(factory(reference, expected)):
            def set_instruction(self, proposed):
                require(self.seed == seed and self.expert_info == episode["scene_parameters"], "The official expert accepted different scene parameters")
                if proposed != prompt:
                    self.event("replayed_original_instruction", generated_instruction_sha256=physics.digest(str(proposed).encode()),
                               replayed_instruction_sha256=gate["instruction_sha256"])
                super().set_instruction(prompt)

        return ArchivedPrompt

    class FreshOriginal(trial.OriginalInputCapture):
        def verify_first_query(self, request):
            check_scene(initial, self.env.initial_telemetry)
            super().verify_first_query(request)

    evaluator, client = ref.load_evaluator(cli)
    with patch.object(trial.locked, "locked_env_class", exact_scene), patch.object(trial.locked, "GuardedConnection", FreshOriginal), \
            patch.object(trial.paired, "query_hook", trial.capture_first_two(trial.paired.query_hook, source_queries)):
        trial.locked.evaluate_one(ref, evaluator, client, cli, journal, gate, expected_server)
    journal.summary()
    current, = journal.records[TASK]
    return (folder / current["trajectory"]).parent


def audit_capture(source, recorded, new_dir, relative_root, server):
    old, old_initial, old_motion, old_queries, old_actions, old_hashes = source
    new, new_initial, new_motion, new_queries, new_actions, new_hashes = recorded
    scene_fields = ("actual_seed", "run_seed", "setting", "scene_parameters", "instruction_type", "instruction", "step_limit")
    require(all(old[k] == new[k] for k in scene_fields), "New official motion is linked to a different scene or prompt")
    check_scene(old_initial, new_initial)
    common = min(len(old_queries), len(new_queries))
    require(all(old_queries[k]["noise"] == new_queries[k]["noise"] for k in range(common)), "Recorded shared BF16 noise changed")
    packets = []
    for chunk in range(min(2, len(new_queries))):
        query = new_queries[chunk]
        wire = new_dir / f"observations/chunk_{chunk:03d}.npz"
        require(query["saved_observation"] == str(wire.relative_to(new_dir)), "Missing exact original input packet")
        _, commands, _ = replay.load_observation(replay.Recording(wire, new, query), np)
        steps = range(chunk * CHUNK, min((chunk + 1) * CHUNK, new["timesteps"]))
        require(matches_commands([new_actions[t] for t in steps], commands), "Packet action prefix differs from executed motion")
        shared_steps = [t for t in steps if t in old_actions]
        current = np.asarray([new_actions[t] for t in shared_steps], dtype=np.float32)
        archival = np.asarray([old_actions[t] for t in shared_steps], dtype=np.float32)
        packets.append({"chunk": chunk, "packet": str(wire.relative_to(relative_root)), "sha256": replay.hash_file(wire),
                        "noise": query["noise"], "input_sha256": query["input_sha256"], "executed_commands": len(steps),
                        "changed_input_fields": [k for k, v in query["input_sha256"].items() if v != old_queries[chunk]["input_sha256"][k]],
                        "common_executed_commands": len(shared_steps), "byte_exact_common_commands": sum(
                            a.tobytes() == b.tobytes() for a, b in zip(current, archival, strict=True))})
    old_q1, new_q1 = old_motion["q1"], new_motion["q1"]
    q1_shift = (None if new_q1 is None else
                (np.asarray(new_q1["tcp_minus_button_mm"]) - np.asarray(old_q1["tcp_minus_button_mm"])).tolist())
    return {"status": "captured" if len(packets) == 2 else "scored_before_q1", "seed": old["actual_seed"],
            "scene_parameters": old["scene_parameters"], "archival_original_success": old["official_success"],
            "original_l4_success": new["official_success"], "outcome_changed": old["official_success"] is not new["official_success"],
            "archival_steps": old["timesteps"], "original_l4_steps": new["timesteps"],
            "archival_sha256": old_hashes, "original_l4_sha256": new_hashes, "packets": packets, "gpu_uuid": server["gpu_uuid"],
            "original_l4_episode": str((new_dir / "episode.json").relative_to(relative_root)),
            "recorded_noise_queries_matched": common, "archival_motion": old_motion, "original_l4_motion": new_motion,
            "initial_geometry_change": geometry_change(old_initial, new_initial, old_motion["side"]),
            "q1_tcp_minus_button_change_xyz_mm": q1_shift,
            "closed_precontact_q1_available": bool(new_q1 and new_q1["physically_closed_at_input"] and not new_q1["earlier_alarm_contact"])}


def check_capture_environment(runtime, sources):
    proof = read_object(runtime / "failure_atlas/official_randomized_textures.json")
    require(proof["revision"] == TEXTURE_REVISION and proof["central_sha256"] == CENTRAL_SHA and proof["manifest_sha256"] == MANIFEST_SHA,
            "Official Randomized texture receipt differs")
    labels = {motion[1]["scene_randomization"][surface] for motion, _ in sources.values()
              for surface in ("table_texture", "wall_texture")}
    for label in labels:
        name = PurePosixPath(label)
        require(len(name.parts) == 2 and name.parts[0] == "unseen" and name.name.isdecimal(), "Unexpected archived texture name")
        file = runtime / "RoboTwin/assets/background_texture" / f"{label}.png"
        info = proof["files"][file.name]
        require(file.stat().st_size == info["bytes"] and replay.hash_file(file) == info["sha256"], f"Official texture differs: {label}")
    device = list(csv.reader(subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,uuid", "--format=csv,noheader"], text=True).splitlines(), skipinitialspace=True))
    require(len(device) == 1 and device[0][0] == "NVIDIA L4" and device[0][1].strip()
            and shutil.which("ffmpeg"), "Expected a single L4 and the official video encoder")
    return device[0][1].removeprefix("GPU-")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", required=True, type=Path, help="Public original Atlas runs/click_alarmclock")
    for flag in ("runtime-root", "urdf", "output"):
        parser.add_argument("--" + flag, type=Path)
    parser.add_argument("--port", type=int, default=8040)
    parser.add_argument("--panel", choices=tuple(PANELS), default="closed-precontact")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--source-only", action="store_true")
    mode.add_argument("--capture", action="store_true")
    args = parser.parse_args()
    if (args.capture and (not args.runtime_root or not args.output)) or not 0 < args.port < 65536:
        parser.error("Capture requires a runtime, a fresh output directory and the existing original service port")
    if args.urdf is None and args.runtime_root is None:
        parser.error("Provide the pinned URDF or a prepared runtime")
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.resolve())
    urdf = args.urdf or args.runtime_root / URDF
    arms = physics.arms_from_urdf(urdf)
    anchors = PANELS[args.panel]
    protocol, sources = read_sources(args.source_run, arms, anchors)
    base = {"schema": SCHEMA, "panel": args.panel, "source_run_sha256": replay.hash_file(args.source_run / "run.json"),
            "scope": "Public observed scenes, original policy. Archival and fresh L4 outcomes remain separate.",
            "source_probe_sha256": replay.hash_file(Path(__file__).resolve()), "urdf_sha256": replay.hash_file(urdf),
            "archived_panel": [{"seed": seed, "official_success": motion[0]["official_success"], "sha256": motion[-1],
                                "physically_closed_at_q1_input": motion[2]["q1"]["physically_closed_at_input"],
                                "scene_parameters": motion[0]["scene_parameters"], "source_gpu": server["gpu_name"],
                                "source_gpu_uuid": server["gpu_uuid"]} for seed, (motion, server) in sources.items()]}
    if args.source_only:
        write_report(base, None)
        return 0

    import run_alarmclock_edit_trial as trial

    require(not args.output.exists() and not args.output.is_relative_to(args.source_run)
            and not any(args.output.is_relative_to(args.runtime_root / name) for name in ("model", "RoboTwin", "lingbot-vla")),
            "Recapture requires a fresh output outside all source data and runtime files")
    gpu_uuid = check_capture_environment(args.runtime_root, sources)
    ref = trial.paired.load_phase1(trial.locked.WSP / "phase1/phase1_eval.py")
    expected = {**trial.paired.artifact_identity("original", replay.SOURCE_SHA), "lingbot_commit": replay.LINGBOT_REVISION,
                "policy_precision": "bfloat16", "gpu_name": "NVIDIA L4", "gpu_uuid": gpu_uuid}
    args.output.mkdir(parents=True)
    rows, where = [], Path.cwd()
    with ref.run_lock(args.output):
        write_report(base, args.output / "source_panel.json")
        for seed, (motion, _) in sources.items():
            destination = args.output / f"seed{seed}" / "original"
            try:
                folder = capture(args, ref, protocol, motion, destination, expected, trial)
                row = audit_capture(motion, read_motion(folder, arms), folder, args.output, read_object(destination / "server-source.json"))
            except (OSError, ValueError, RuntimeError, KeyError) as error:
                row = {"seed": seed, "status": "capture_or_audit_error", "archival_original_success": motion[0]["official_success"],
                       "error": f"{type(error).__name__}: {error}", "detail": str(error.__cause__ or error)}
            finally:
                os.chdir(where)
            rows.append(row)
            result = {**base, "complete": len(rows) == len(anchors) and all(x["status"] != "capture_or_audit_error" for x in rows),
                      "q1_packets": sum(x["status"] == "captured" for x in rows), "fresh_scenes": rows}
            result["content_sha256"] = digest_json(result)
            write_report(result, args.output / "capture_summary.json")
            print(json.dumps({"seed": seed, "status": row["status"]}), flush=True)
    return int(not result["complete"])


if __name__ == "__main__":
    raise SystemExit(main())
