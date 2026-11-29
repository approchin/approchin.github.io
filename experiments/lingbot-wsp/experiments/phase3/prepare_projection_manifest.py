#!/usr/bin/env python3
"""Select the seven V4 development captures from a completed paired V2 run."""

from argparse import ArgumentParser
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase2"))
import paired_eval as paired


TASK_ROLES = {
    "stack_bowls_three": ("original", "regression"),
    "rotate_qrcode": ("original", "regression"),
    "place_bread_basket": ("astra_v2", "keep"),
    "place_can_basket": ("astra_v2", "keep"),
    "move_stapler_pad": ("astra_v2", "keep"),
    "place_object_stand": ("astra_v2", "keep"),
    "stack_bowls_two": ("astra_v2", "check"),
}
V2_SHA = "ef0dd7490c5af70d633cee418fd6df96d80f00e2cab9fb64a949e6bc184d7f74"


def build_manifest(original, edited):
    report = io.StringIO()
    with redirect_stdout(report):
        code = paired.compare(SimpleNamespace(original=original, edited=edited, require_all=False))
    comparison = json.loads(report.getvalue())
    if code or comparison["pairs_on_different_physical_gpu"] or comparison["edited_sha256"] != V2_SHA:
        raise ValueError("Capture one complete same-device V2 pair per task before fitting V4")

    branches = {"original": original, "astra_v2": edited}
    captures = {}
    for label, branch in branches.items():
        protocol, cases, _ = paired.paired_rows(branch)
        if protocol["split"] != "dev" or protocol["run_seed"] != 1 or not protocol["save_dev_observations"]:
            raise ValueError("V4 requires run_seed=1 development records with all observations")
        for task, (owner, role) in TASK_ROLES.items():
            if label != owner:
                continue
            if len(cases.get(task, ())) != 1:
                raise ValueError(f"Capture exactly one paired scene for {task}")
            seed, (episode, queries, _) = next(iter(cases[task].items()))
            if not episode["official_success"]:
                raise ValueError(f"The selected {owner} protection or repair state is missing for {task}")
            directory = (branch / episode["trajectory"]).resolve().parent
            if not directory.is_relative_to(branch) or any(
                not row.get("saved_observation") or not (directory / row["saved_observation"]).is_file()
                for row in queries.values()
            ):
                raise ValueError(f"Missing fixed-input observations for {task}")
            captures[task] = {"task": task, "arm": owner, "role": role, "seed": seed,
                              "collected_run": str(branch), "case_dir": str(directory), "initial_exact": True}
    return {"captures": captures}


def main():
    cli = ArgumentParser(description=__doc__)
    for name in ("original", "edited", "output"):
        cli.add_argument("--" + name, required=True, type=lambda value: Path(value).resolve())
    args = cli.parse_args()
    result = build_manifest(args.original, args.edited)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
