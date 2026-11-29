"""Read original A100 crossed-noise artifacts and measure five verified action tokens."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile

import numpy as np

from alarmclock_readout_ablation import ARM_SLICES, tcp_points
from measure_alarmclock import arms_from_urdf

parser = argparse.ArgumentParser()
parser.add_argument("--development-originals", type=Path, required=True)
parser.add_argument("--crossed-commands", type=Path, required=True)
parser.add_argument("--urdf", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()

with tarfile.open(args.development_originals, "r:gz") as archive:
    devices = {json.load(archive.extractfile(path)).get("gpu_name")
               for path in archive.getnames() if path.endswith("/server-source.json")}
assert devices and all("A100" in name for name in devices)
arms = arms_from_urdf(args.urdf)
results = []
with tarfile.open(args.crossed_commands, "r:gz") as archive:
    report = json.load(archive.extractfile("./observation_probe_result.json"))
    for group in report["pairs"]:
        assert group["both_natural_replies_byte_exact"] and group["shared_executed_commands"] >= 5
        raw = archive.extractfile("./" + group["commands_archive"]).read()
        assert hashlib.sha256(raw).hexdigest() == group["commands_sha256"]
        with np.load(io.BytesIO(raw), allow_pickle=False) as data:
            bits, commands = data["inputs"], data["commands"]
            assert bits.shape == (16, 4) and commands.shape == (16, 50, 14) and commands.dtype == np.float32
            assert {tuple(row) for row in bits} == {tuple(i >> k & 1 for k in range(4)) for i in range(16)}
            means = {}
            side = tuple(ARM_SLICES).index(group["arm"])
            for scene in (0, 1):
                for noise in (0, 1):
                    row = np.flatnonzero((bits == np.array([scene, scene, scene, noise])).all(axis=1)).item()
                    z = tcp_points(commands[row, :5], arms)[side, :, 2] * 1000
                    means[scene, noise] = float(z.mean() - z[0])
        differences = [means[1, noise] - means[0, noise] for noise in (0, 1)]
        results.append({
            "comparator_seed": group["comparator_seed"], "rise_seed": group["rise_seed"],
            "comparator_official_success": group["comparator_official_success"],
            "observed_case_kind": group["group_kind"], "active_arm": group["arm"],
            "archived_fixed_input_commands_sha256": group["commands_sha256"], "source_inputs_byte_exact": True,
            "common_executed_prefix_length": group["shared_executed_commands"],
            "same_noise_rising_minus_comparator_mm": [round(n, 4) for n in differences],
            "active_means_mm": [[round(means[scene, noise], 4) for noise in (0, 1)] for scene in (0, 1)],
        })
document = {
    "schema": "wsp-alarmclock-a100-archived-q1-noise-early-window-v1",
    "source_archive_sha256": hashlib.sha256(args.crossed_commands.read_bytes()).hexdigest(),
    "urdf_sha256": hashlib.sha256(args.urdf.read_bytes()).hexdigest(),
    "source_gpu_names": sorted(devices),
    "definition": "Mean active wrist target z of original action tokens 0--4 minus token 0 height, read from archived fixed-input original commands. No new policy forward or physical rollout.",
    "pairs": results,
}
args.output.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n")
print(json.dumps({"pairs": results, "sha256": hashlib.sha256(args.output.read_bytes()).hexdigest()}, sort_keys=True))
