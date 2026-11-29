#!/usr/bin/env python3
"""Reconstruct a resumable original baseline from ordered Atlas snapshots."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile
from tempfile import TemporaryDirectory

from summarize import DEFAULT_CATALOG, official_tasks, summarize


def member_path(name):
    relative = PurePosixPath(name)
    if not relative.parts or relative.is_absolute() or ".." in relative.parts or "\\" in name:
        raise ValueError(f"Unsafe snapshot path: {name!r}")
    return relative


def read_snapshot(source, staging, previous, tasks):
    with tarfile.open(source, "r|gz") as archive:
        first = archive.next()
        if first is None or first.name != "snapshot_manifest.json" or not first.isfile():
            raise ValueError(f"Missing embedded manifest in {source.name}")
        with archive.extractfile(first) as stream:
            manifest = json.load(stream)
        committed = manifest["committed"]
        added = manifest["includes"]
        if (manifest["schema"] != "lingbot-atlas-archive-v1" or manifest["baseline_target"] != 5000
                or len(added) != len(set(added)) or set(added) != committed.keys() - previous.keys()
                or any(committed[key] != value for key, value in previous.items())):
            raise ValueError(f"Snapshot chain does not extend the preceding manifest: {source.name}")

        episodes = {}
        for key in added:
            task, _, index = key.partition("/")
            entry = committed[key]
            path = member_path(entry["path"])
            if (task not in tasks or not index.isascii() or not index.isdecimal()
                    or len(path.parts) != 6 or path.parts[:4] != ("runs", task, task, "rollouts")
                    or path.name != "episode.json" or not path.parent.name.startswith(f"{index}_seed")):
                raise ValueError(f"Invalid episode path for {key}: {path}")
            episodes[path] = entry
        if len(episodes) != len(added):
            raise ValueError(f"Duplicate episode paths in {source.name}")

        rollout_dirs = {path.parent for path in episodes}
        extracted = set()
        while member := archive.next():
            path = member_path(member.name)
            if path in extracted or path.name == "snapshot_manifest.json":
                raise ValueError(f"Duplicate snapshot member: {path}")
            extracted.add(path)
            if "rollouts" in path.parts:
                if len(path.parts) < 5 or PurePosixPath(*path.parts[:5]) not in rollout_dirs:
                    raise ValueError(f"Unlisted rollout: {path}")
            destination = staging / path
            if member.isdir():
                destination.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                destination.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(member) as stream, destination.open("wb") as target:
                    shutil.copyfileobj(stream, target)
            else:
                raise ValueError(f"Unsupported snapshot member type: {path}")

        for path, entry in episodes.items():
            if path not in extracted:
                raise ValueError(f"Missing archived episode: {path}")
            raw = (staging / path).read_bytes()
            row = json.loads(raw)
            if (hashlib.sha256(raw).hexdigest() != entry["sha256"]
                    or row["actual_seed"] != entry["actual_seed"]
                    or row["official_success"] is not entry["official_success"]):
                raise ValueError(f"Episode bytes or outcome differ from the manifest: {path}")
    return manifest


def restore(sources, output, catalog):
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Restore to a new directory: {output}")
    tasks = set(official_tasks(catalog))
    with TemporaryDirectory(prefix=".atlas-restore-", dir=output.parent) as scratch:
        staging = Path(scratch) / "failure_atlas"
        staging.mkdir()
        previous = {}
        for source in sources:
            manifest = read_snapshot(source, staging, previous, tasks)
            previous = manifest["committed"]
        runs = sorted(path.parent for path in (staging / "runs").glob("*/run.json"))
        report = summarize(runs, catalog)
        coverage = report["coverage"]
        if (coverage["official_scored_episodes"] != len(previous)
                or coverage["atlas_valid_episodes"] != len(previous) or report["integrity_issues"]
                or any(not run["included"] for run in report["runs"])):
            raise ValueError("The restored episodes do not pass the official baseline protocol audit")
        (staging / "snapshot_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        staging.rename(output)
    return coverage


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshots", type=Path, nargs="+", help="Archive files in chronological order")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    args = parser.parse_args()
    try:
        coverage = restore(args.snapshots, args.output.absolute(), args.catalog)
    except (OSError, ValueError, KeyError, tarfile.TarError) as error:
        parser.error(str(error))
    print(f"Restored {coverage['official_scored_episodes']} official episodes across "
          f"{coverage['tasks_with_official_results']} tasks. "
          f"{coverage['atlas_valid_episodes']} passed the full evidence audit.")
