#!/usr/bin/env python3
"""Archive baseline commits and the manifests needed to resume them in another runtime."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile


def archive_run(atlas, output, manifest_path, prior):
    if output.exists() or manifest_path.exists():
        raise FileExistsError("Use a new archive and manifest name for each baseline snapshot")
    previous = json.loads(prior.read_text())["committed"] if prior else {}
    committed = {}
    selected = []
    roots = sorted(path.parent for path in (atlas / "runs").glob("*/run.json"))
    for episode in sorted((atlas / "runs").glob("*/*/rollouts/*/episode.json")):
        raw = episode.read_bytes()
        data = json.loads(raw)
        task = episode.parents[2].name
        key = f"{task}/{data['episode_index']:03d}"
        if data["task"] != task or type(data["official_success"]) is not bool:
            raise ValueError(f"Invalid committed scene in {episode}")
        info = {"path": str(episode.relative_to(atlas)), "sha256": hashlib.sha256(raw).hexdigest(),
                "actual_seed": data["actual_seed"], "official_success": data["official_success"]}
        if key in committed:
            raise ValueError(f"Duplicate official episode index: {key}")
        if key in previous:
            if previous[key] != info:
                raise ValueError(f"Baseline committed episode changed: {key}")
        else:
            selected.append((key, episode.parent))
        committed[key] = info
    if missing := previous.keys() - committed.keys():
        raise ValueError(f"Restore previously archived episodes before continuing. Missing: {', '.join(sorted(missing))}")
    payload = {"schema": "lingbot-atlas-archive-v1", "includes": [key for key, _ in selected],
               "committed": committed, "baseline_target": 5000}
    content = (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode()
    partial = output.with_suffix(".part")
    with tarfile.open(partial, "w:gz", compresslevel=4) as bundle:
        roster = tarfile.TarInfo("snapshot_manifest.json")
        roster.size = len(content)
        bundle.addfile(roster, io.BytesIO(content))
        for name in ("official_baseline_receipt.json", "official_randomized_textures.json", "source_receipt.json",
                     "pilot_resource.csv", "pilot_audit.json", "sweep_visits.jsonl", "sweep_progress.json",
                     "policy_interleave.json", "policy_interleave_3.json", "fifth_handoff_receipt.json"):
            entry = atlas / name
            if entry.is_file():
                bundle.add(entry, arcname=name)
        for run in roots:
            for name in ("run.json", "server-source.json", "stages.jsonl", "infra_errors.jsonl", "summary.json"):
                entry = run / name
                if entry.is_file():
                    bundle.add(entry, arcname=str(entry.relative_to(atlas)))
            resume = run / run.name / "resume.json"
            if resume.is_file():
                bundle.add(resume, arcname=str(resume.relative_to(atlas)))
        for _, directory in selected:
            bundle.add(directory, arcname=str(directory.relative_to(atlas)))
    partial.replace(output)
    manifest_path.write_bytes(content)
    print(f"Archived {len(selected)} new official episodes, {len(committed)} cumulative, {output.stat().st_size} bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("atlas", "output", "manifest"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--prior", type=Path)
    args = parser.parse_args()
    archive_run(args.atlas.resolve(), args.output.resolve(), args.manifest.resolve(), args.prior)
