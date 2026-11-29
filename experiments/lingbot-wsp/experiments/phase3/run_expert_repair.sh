#!/usr/bin/env bash
set -euo pipefail

if (( $# != 5 )); then
    echo 'Usage: run_expert_repair.sh TASK VARIANT SHA256 REFERENCE_PANEL REPAIR_PANEL' >&2
    exit 2
fi

task=$1
variant=$2
digest=$3
reference="$4/$task/dev/original"
output=$5
[[ $task =~ ^[a-z0-9_]+$ && $variant =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ && $variant != original ]]
[[ $digest =~ ^[0-9a-f]{64}$ && -s "$reference/run.json" ]]

root=${WSP_RUNTIME_ROOT:-/content/lingbot_v1_wsp}
source_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
sim="$root/sim/bin/python"
target="$output/$task"
[[ ! -e "$target/paired_record.json" ]] || exit 0
seed=$(
    "$sim" - "$reference" "$task" <<'PY'
from pathlib import Path
import json
import sys

origin = Path(sys.argv[1])
protocol = json.loads((origin / "run.json").read_text())["protocol"]
if protocol["tasks"] != [sys.argv[2]] or protocol["split"] != "dev" or protocol["episodes_per_task"] != 1:
    raise ValueError("This entry point repairs a single-task development screen")
if list(origin.glob("*/rollouts/*/episode.json")):
    raise ValueError("An original rollout already exists. Use its verified expert receipt.")
print(protocol["run_seed"])
PY
)

if [[ -f "$root/graphics.env" ]]; then source "$root/graphics.env"; fi
export XDG_RUNTIME_DIR="$root/xdg-runtime" PYTHONHASHSEED=0 OMP_NUM_THREADS=2
if [[ -x /usr/local/cuda-12.8/bin/nvcc ]]; then
    export CUDA_HOME=/usr/local/cuda-12.8
    export PATH="$CUDA_HOME/bin:$PATH"
fi
unset DISPLAY

mkdir -p "$target"
proof="$target/precheck"
if [[ ! -s "$proof/selection.json" ]]; then
    attempt=$(mktemp -d "$target/.expert-XXXXXX")
    timeout 360 "$sim" -u "$source_dir/phase3/select_expert_scene.py" --task "$task" --reference-run "$reference" \
        --output "$attempt/precheck" --lingbot-root "$root/lingbot-vla" --robotwin-root "$root/RoboTwin" \
        --phase1-runner "$source_dir/phase1/phase1_eval.py" > "$target/expert_only.log" 2>&1
    mv "$attempt/precheck" "$proof"
    rmdir "$attempt"
fi
for arm in original "$variant"; do
    arm_task="$target/dev/$arm/$task"
    mkdir -p "$arm_task"
    if [[ ! -e "$target/dev/$arm/run.json" ]]; then
        cp "$proof/$task/resume.json" "$arm_task/resume.json"
    fi
done

export WSP_PANEL_ROOT="$output" WSP_PAIR_SEED="$seed" WSP_PAIR_PURPOSE=screening
export WSP_SAVE_DEV_OBS=0 WSP_TASK_PROBES=0
bash "$source_dir/phase3/run_resident_pairs.sh" "$variant" "$digest" dev 1 "$task"
