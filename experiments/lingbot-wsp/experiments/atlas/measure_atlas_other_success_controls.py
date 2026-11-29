#!/usr/bin/env python3
"""Reconstruct four public official-original task scorers at archived action ends."""
import argparse
import ast
from collections import Counter, defaultdict
from functools import lru_cache
import json
from pathlib import Path, PurePosixPath
import tarfile
from types import MethodType, SimpleNamespace

import numpy as np

if __package__:
    from . import inspect_failure_candidates as atlas, measure_atlas_manipulation as base
else:
    import inspect_failure_candidates as atlas
    import measure_atlas_manipulation as base


INDEX_SHA = "cb443e4f762301f1059d483ec9a2bef9874b84a909c1decfd1ee387cca0276fe"
HEAD = "a0b368225f5b7480eaee99df6632516ff81fad98c1cda906df9509432e0ac8b0"
TASKS = {"grab_roller", "move_playingcard_away", "stack_blocks_two", "stack_bowls_two"}
FILES = {"episode.json","atlas.json","trajectory.jsonl","physics.jsonl.gz"}
HELPERS = ("_base_task.py","robot/robot.py")
NUMBER = base.number
SUBSTEPS = {"intermediate_scorer_states":"Only action-end physics was saved. The official scorer examines intermediate simulator substeps."}
ACTORS = {"grab_roller":("roller",),"move_playingcard_away":("playingcards",),
          "stack_blocks_two":("block1","block2"),"stack_bowls_two":("bowl1","bowl2")}


@lru_cache(maxsize=None)
def official_method(file, owner, name):
    # Importing the simulator would initialize unnecessary dependencies. Compile
    # only the archived, SHA-checked method, with NumPy as its sole global dependency.
    path = atlas.ACTOR_SOURCES/file
    tree = ast.parse(path.read_bytes())
    cls, = [n for n in tree.body if isinstance(n,ast.ClassDef) and n.name == owner]
    method, = [n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name == name]
    namespace = {"np":np}
    exec(compile(ast.Module(body=[method],type_ignores=[]),str(path),"exec"),namespace)
    return namespace[name]


def source_goal_mask(task, initial, states, commands):
    robot = SimpleNamespace()
    env = SimpleNamespace(robot=robot, table_z_bias=initial["scene_randomization"]["table_z_bias"])
    for side in base.SIDES:
        name = "is_"+side+"_gripper_"+("close" if task == "grab_roller" else "open")
        setattr(robot,name,MethodType(official_method("robot/robot.py","Robot",name),robot))
        setattr(env,name,MethodType(official_method("_base_task.py","Base_Task",name),env))
    poses = {}
    for actor in ACTORS[task]:
        poses[actor] = SimpleNamespace()
        setattr(env,actor,SimpleNamespace(get_pose=lambda pose=poses[actor]:pose))
    scorer = official_method(task+".py",task,"check_success")
    values = []
    for sample,(left,right) in zip(states,commands):
        robot.left_gripper_val,robot.right_gripper_val = left,right
        for actor,pose in poses.items():
            pose.p = np.asarray(sample["objects"][actor]["pose"][:3],dtype="<f4")
        values.append(bool(scorer(env)))
    return np.asarray(values,dtype=bool)


def intervals(mask):
    edges = np.diff(np.r_[False,mask,False].astype(np.int8))
    return [[int(lo),int(hi-1)] for lo,hi in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))]


def rows(task, initial, states):
    """Return named strict spatial margins in metres plus pose facts for each action."""
    if task == "grab_roller":
        z = base.pose(states,"roller")[:,2]
        return ("Roller root world Z >800 mm and both normalized gripper commands <0.2.",
                {"roller_root_above_800mm": z-.8}, {"roller_root_z_mm":z*1000})
    if task == "move_playingcard_away":
        x = base.pose(states,"playingcards")[:,0]
        return ("Absolute world X of the playing-cards actor root >230 mm and both normalized gripper commands >0.8.",
                {"cards_abs_root_x_above_230mm": np.abs(x)-.23},{"playingcards_root_x_mm":x*1000})
    if task == "stack_blocks_two":
        delta = (base.pose(states,"block2")-base.pose(states,"block1"))[:,:3]
        errors = delta-[0,0,.05]
        span = np.array([.025,.025,.012])-np.abs(errors)
        return ("Named block2 root relative to block1 must be within strict XYZ tolerances [25,25,12] mm of [0,0,50] mm; both gripper commands >0.8.",
                {f"named_block_pair_{label}":span[:,i] for i,label in enumerate("xyz")},
                {"block2_minus_block1_xyz_mm":1000*delta})
    low, high = base.pose(states,"bowl1")[:,:3], base.pose(states,"bowl2")[:,:3]
    bias = initial["scene_randomization"]["table_z_bias"]
    atlas.check(atlas.atlas.is_number(bias),"Invalid archived table height bias")
    # Python sorted() in the scorer preserves bowl1 first on an exact Z tie.
    swap = low[:,2] > high[:,2]
    low, high = np.where(swap[:,None],high,low), np.where(swap[:,None],low,high)
    dxy = high[:,:2]-low[:,:2]
    height_error = np.column_stack([low[:,2]-(.74+bias),high[:,2]-(.77+bias)])
    return ("Sort both actor roots by current world Z. Absolute XY differences must each be <40 mm. "
            "Lower Z <760 mm + table bias and upper Z <790 mm + table bias. Both normalized gripper commands >0.8.",
            {"ranked_pair_x":.04-np.abs(dxy[:,0]),"ranked_pair_y":.04-np.abs(dxy[:,1]),
             "lower_bowl_height_upper_bound":.02-height_error[:,0],"upper_bowl_height_upper_bound":.02-height_error[:,1]},
            {"higher_minus_lower_xy_mm":1000*dxy,"sorted_bowl_z_mm":1000*np.column_stack([low[:,2], high[:,2]]),
             "sorted_z_minus_target_mm":1000*height_error,"lower_bowl_identity":np.where(swap,"bowl2","bowl1")})


def measure(task, initial, states, actions):
    try:
        rule, margins, facts = rows(task,initial,states)
        raw, applied_telemetry = base.command_data(states,actions)
        native = np.asarray([r["state_after"] for r in actions],float)
        atlas.check(native.shape == (len(states),14),"Expected action-end normalized joint state")
        applied = native[:,[6,13]]
        # Both derive from robot.<side>_gripper_val; telemetry rounds to seven decimals.
        atlas.check(np.isfinite(applied).all() and np.max(np.abs(applied-applied_telemetry)) <= 5.01e-8,
                    "Recorded normalized commands and same-step robot state disagree")
    except KeyError as error:
        field = str(error.args[0])
        return {"observed_pattern":"missing_official_scorer_field","missing_official_fields":[field],
                "missing_observations":{field:"Required at reset or at one or more completed actions.",**SUBSTEPS}}
    atlas.check(all(np.isfinite(m).all() and m.shape == (len(states),) for m in margins.values()),"Invalid geometric margins")
    grip = applied < .2 if task == "grab_roller" else applied > .8
    gates = {k:m > 0 for k,m in margins.items()}
    gates.update({s+"_gripper_"+("closed" if task == "grab_roller" else "open"):grip[:,i] for i,s in enumerate(base.SIDES)})
    geom = np.min(np.column_stack(list(margins.values())),axis=1)
    both = grip.all(axis=1)
    qualified = (geom > 0) & both
    ambiguous = (np.abs(geom) <= atlas.EPS) & both
    source_qualified = source_goal_mask(task,initial,states,applied)
    disagreements = source_qualified != qualified
    atlas.check(not (disagreements & ~ambiguous).any(), "Vector gates disagree with the pinned task scorer away from a rounding boundary")

    def at(i):
        if i is None:
            return None
        data = {k:(v[i].item() if v.dtype.kind in ("U","S") else NUMBER(v[i])) for k,v in facts.items()}
        return {"action":int(i),**data,"spatial_margins_mm":{k:NUMBER(v[i]*1000) for k,v in margins.items()},
                "raw_gripper_left_right":NUMBER(raw[i]),"applied_gripper_left_right":NUMBER(applied[i]),
                "condition_flags":{k:bool(v[i]) for k,v in gates.items()},"all_conditions":bool(qualified[i])}

    start = base.first(qualified)
    pattern = ("all_official_conditions_at_sampled_action_end" if start is not None else
               "sample_within_rounding_band_of_strict_goal" if ambiguous.any() else
               "no_joint_goal_sample_at_completed_actions")
    return {"observed_pattern":pattern,"official_geometry":rule,"missing_official_fields":[],
            **({"table_z_bias_mm":NUMBER(1000*initial["scene_randomization"]["table_z_bias"]),
                "sorted_strict_height_upper_bounds_mm":NUMBER(np.array([760,790])+1000*initial["scene_randomization"]["table_z_bias"])}
               if task == "stack_bowls_two" else {}),
            "missing_observations":SUBSTEPS,"condition_spans":{k:base.sample_span(v) for k,v in gates.items()},
            "geometry_simultaneous":base.sample_span(geom > 0),"grippers_simultaneous":base.sample_span(both),
            "all_sampled_goal_conditions":base.sample_span(qualified),
            "pinned_scorer_replay":{"compared_action_ends":len(states),"joint_goal_intervals_inclusive":intervals(source_qualified),
                                    "different_from_named_predicates":base.sample_span(disagreements)},
            "all_sampled_goal_intervals_inclusive":intervals(qualified),"first_sampled_goal":at(start),"terminal":at(len(states)-1),
            "near_spatial_boundary_with_required_grippers":base.sample_span(ambiguous),
            "goal_samples_outside_1um_rounding_band":int(((geom > atlas.EPS) & both).sum())}


def episode_row(task, path, folder, raw, receipt):
    e, meta = (json.loads(raw[k]) for k in ("episode.json","atlas.json"))
    hashes = {k:atlas.sha(v) for k,v in raw.items()}
    atlas.check(receipt["actual_seed"] == e["actual_seed"] and receipt["official_success"] is e["official_success"] and
                receipt["sha256"] == hashes["episode.json"] and all(e[k] == meta[k] for k in atlas.atlas.EPISODE_IDENTITY)
                and e["setting"] == "demo_randomized" and e["instruction_type"] == "unseen" and e["task"] == task,
                "Wrong committed original scene identity")
    actions = [r for r in map(json.loads,raw["trajectory.jsonl"].splitlines()) if r["event"] == "executed_action"]
    atlas.check(len(actions) == e["timesteps"] and all(r["timestep"] == i and r["chunk_index"] == i//50 for i,r in enumerate(actions))
                and all(r["official_eval_success"] is False for r in actions[:-1])
                and actions[-1]["official_eval_success"] is e["official_success"],"Official outcome/trajectory mismatch")
    measured = atlas.analyze_physics(e,meta,raw["physics.jsonl.gz"],lambda initial,states:measure(task,initial,states,actions))
    if measured.get("pattern") == "telemetry_incomplete":
        measured = {"observed_pattern":"incomplete_physics","missing_official_fields":["complete_physics"],
                    "missing_observations":{"complete_physics":measured["status"],**SUBSTEPS}}
    return {"seed":e["actual_seed"],"official_success":e["official_success"],"original_failure_mode":meta["failure_mode"],
            "original_failure_stage":meta["failure_stage"],"steps":e["timesteps"],"scene_parameters":e["scene_parameters"],
            "source":str(path),"episode_directory":str(folder),"artifact_sha256":hashes,"measurements":measured}


def report(index_path):
    atlas.check(base.archive_file_sha(index_path) == INDEX_SHA, "Expected verified public Atlas 1050 recovery index")
    index = json.loads(index_path.read_bytes())
    declared, recorded, details, all_modes = {}, set(), defaultdict(list), {}
    for item in index["archive_order"]:
        name = item["name"]
        path = index_path.parent/name
        atlas.check(Path(name).name == name and path.stat().st_size == item["bytes"] and base.archive_file_sha(path) == item["sha256"],
                    "Public increment differs from its recovery index")
        with tarfile.open(path,"r|*") as tar:
            first = tar.next()
            atlas.check(first.name == "snapshot_manifest.json","Missing leading snapshot manifest")
            manifest = json.load(tar.extractfile(first))
            committed = manifest["committed"]
            includes = set(manifest["includes"])
            atlas.check(manifest["schema"] == "lingbot-atlas-archive-v1" and len(includes) == item["new_episodes"]
                        and len(committed) == item["cumulative_episodes"] and all(committed[k] == v for k,v in declared.items())
                        and set(committed)-declared.keys() == includes, "Publication chain or increment differs")
            declared = committed
            targets = {PurePosixPath(committed[k]["path"]).parent:k for k in includes}
            selected = {p:k for p,k in targets.items() if k.split("/")[0] in TASKS}
            data, protocols = defaultdict(dict), set()
            for entry in tar:
                if not entry.isfile():
                    continue
                p = PurePosixPath(entry.name)
                if len(p.parts) == 3 and p.parts[0] == "runs" and p.parts[1] in TASKS and p.name == "run.json":
                    task = p.parts[1]
                    run = json.load(tar.extractfile(entry))
                    atlas.check_protocol(run,task,True)
                    source = run["protocol"]["robotwin_file_sha256"]
                    atlas.check(all(source["envs/"+h] == atlas.sha((atlas.ACTOR_SOURCES/h).read_bytes()) for h in HELPERS),
                                "Official gripper scorer helper source differs")
                    protocols.add(task)
                elif p.parent in targets and p.name == "atlas.json":
                    blob = tar.extractfile(entry).read()
                    slot = targets[p.parent]
                    atlas.check(slot not in all_modes, "Repeated Atlas status")
                    all_modes[slot] = json.loads(blob)["failure_mode"]
                    if p.parent in selected:
                        data[p.parent][p.name] = blob
                elif p.parent in selected and p.name in FILES:
                    atlas.check(p.name not in data[p.parent], "Repeated source evidence member")
                    data[p.parent][p.name] = tar.extractfile(entry).read()
            for folder,slot in sorted(selected.items()):
                task = slot.split("/")[0]
                atlas.check(task in protocols and data[folder].keys() == FILES and slot not in recorded,"Missing or repeated scored episode")
                row = episode_row(task,path,folder,data[folder],committed[slot])
                details[task].append(row)
                recorded.add(slot)
    atlas.check(len(index["archive_order"]) == 39 and len(declared) == len(all_modes) == 1050 and
                atlas.atlas.digest_json(manifest) == HEAD and all_modes.keys() == declared.keys() and
                recorded == {k for k in declared if k.split("/")[0] in TASKS},"Incomplete or different Atlas 1050 head")
    tasks = {}
    for task in sorted(TASKS):
        cases = sorted(details[task],key=lambda r:r["seed"])
        n = sum(r["official_success"] for r in cases)
        atlas.check(len({r["seed"] for r in cases}) == len(cases), "Duplicate task/seed")
        measurements = [r["measurements"] for r in cases]
        tasks[task] = {"episodes":cases,"total":len(cases),"official_successes":n,
            "patterns_among_official_failures":dict(Counter(r["measurements"]["observed_pattern"] for r in cases if not r["official_success"])),
            "episodes_with_missing_observations":dict(Counter(k for m in measurements for k in m["missing_observations"])),
            "episodes_with_missing_official_fields":dict(Counter(k for m in measurements for k in m["missing_official_fields"])),
            "scorer_sha256":atlas.sha((atlas.ACTOR_SOURCES/(task+".py")).read_bytes()),
            "episodes_with_all_conditions_sampled":sum(bool(m.get("all_sampled_goal_conditions",{}).get("actions")) for m in measurements),
            "episodes_with_all_conditions_at_terminal":sum(m.get("terminal",{}).get("all_conditions",False) for m in measurements),
            "pinned_source_scorer_action_ends":sum(m.get("pinned_scorer_replay",{}).get("compared_action_ends",0) for m in measurements),
            "pinned_source_scorer_disagreements":sum(m.get("pinned_scorer_replay",{}).get("different_from_named_predicates",{}).get("actions",0) for m in measurements),
            "episodes_with_joint_goal_near_rounding_boundary":sum(bool(m.get("near_spatial_boundary_with_required_grippers",{}).get("actions")) for m in measurements)}
    succeeded = sum(v["official_success"] for v in declared.values())
    return {"schema":"lingbot-sampled-manipulation-conditions-v1","coverage":{"unique_official_episodes":len(declared),
        "official_successes":succeeded,"official_failures":len(declared)-succeeded,
        "original_failure_mode_unclassified":sum(not declared[k]["official_success"] and v == "unclassified" for k,v in all_modes.items()),
        "selected_episodes":len(recorded),"selected_unclassified_failures":sum(not declared[k]["official_success"] and all_modes[k] == "unclassified" for k in recorded)},
        "sampling":"One snapshot per completed zero-based action. Pose measurements and table_z_bias are rounded to seven decimals. Normalized gripper commands come from the same action's archived robot state, checked against the rounded telemetry.",
        "interpretation_checks":{"scorer":"Each group of conditions is tested simultaneously. Positive spatial margins indicate the recorded pose satisfies a strict predicate. The 1 micrometre band flags numerically ambiguous joint geometry with the required gripper state.",
               "source_scorer_replay":"The pinned official task check_success and both robot/base gripper methods also run on the actual archived actor roots, table bias and normalized commands using in-memory pose accessors. This CPU comparison uses F32 poses and performs no simulation or new scoring.",
               "status":"Official outcomes and original failure fields come from the committed records. Intermediate simulation states were not recorded."},
        "tasks":tasks,"source_atlas_index_sha256":INDEX_SHA,"source_archive_count":39,
        "robotwin_revision":atlas.atlas.ROBOTWIN_REVISION,"gripper_scorer_source_sha256":{h:atlas.sha((atlas.ACTOR_SOURCES/h).read_bytes()) for h in HELPERS}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--json", action="store_true", help="Write full per-episode JSON to stdout")
    args = parser.parse_args()
    result = report(args.index)
    if args.output or args.json:
        atlas.atlas.write_report(result,args.output)
    else:
        print(json.dumps({name:{k:v for k,v in row.items() if k in ("total","official_successes","episodes_with_all_conditions_sampled")}
                          for name,row in result["tasks"].items()}))
