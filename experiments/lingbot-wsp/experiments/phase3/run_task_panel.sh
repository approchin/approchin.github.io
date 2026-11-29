#!/usr/bin/env bash
set -euo pipefail

if (( $# != 4 )); then
    echo 'Usage: run_task_panel.sh VARIANT dev|holdout CANDIDATE_DIR CANDIDATE_SHA256' >&2
    exit 2
fi

variant=$1
split=$2
candidate=$3
candidate_sha=$4
original_sha=12153da33b2712d1e17a35a334596f205bb95b6dcd6ad8725ef5d27d6d968752
root=${WSP_RUNTIME_ROOT:-/content/lingbot_v1_wsp}
source_dir=$(cd -- "$(dirname -- "$0")/.." && pwd)
runner="$source_dir/phase2/run_paired.sh"
episodes=${WSP_PANEL_EPISODES:-2}
task_list=${WSP_PAIR_TASKS:-all}
purpose=${WSP_PAIR_PURPOSE:-screening}

if [[ $variant == original || $candidate_sha == "$original_sha" ]]; then
    echo 'Supply a distinct audited candidate checkpoint.' >&2
    exit 2
fi

export WSP_STAGE_LOCAL=1 WSP_RUNTIME_ROOT="$root" WSP_PAIR_TASKS="$task_list" WSP_PAIR_PURPOSE="$purpose"
export WSP_PAIR_OUTPUT_ROOT=${WSP_PANEL_ROOT:-"$root/staging/runs/task_panel_${variant}_${split}"}
export WSP_SAVE_DEV_OBS=${WSP_SAVE_DEV_OBS:-0}
mkdir -p "$WSP_PAIR_OUTPUT_ROOT"

base_status=0
candidate_status=0
WSP_PAIR_PORT=${WSP_PANEL_ORIGINAL_PORT:-8060} bash "$runner" \
  original "$split" "$root/model" "$original_sha" "$episodes" || base_status=$?
WSP_PAIR_PORT=${WSP_PANEL_CANDIDATE_PORT:-8061} bash "$runner" \
  "$variant" "$split" "$candidate" "$candidate_sha" "$episodes" || candidate_status=$?
printf 'original_exit=%d\ncandidate_exit=%d\n' "$base_status" "$candidate_status" > "$WSP_PAIR_OUTPUT_ROOT/execution_status.txt"

coverage=()
if [[ $task_list == all ]]; then coverage+=(--require-all); fi
bash "$runner" compare "$WSP_PAIR_OUTPUT_ROOT/$split/original" \
  "$WSP_PAIR_OUTPUT_ROOT/$split/$variant" "${coverage[@]}" \
  | tee "$WSP_PAIR_OUTPUT_ROOT/paired_comparison.json"
[[ $base_status == 0 && $candidate_status == 0 ]]
python3 - "$WSP_PAIR_OUTPUT_ROOT/paired_comparison.json" <<'PYTHON'
import json
from pathlib import Path
import sys

result = json.loads(Path(sys.argv[1]).read_text())
if result["pairs_on_different_physical_gpu"]:
    raise SystemExit("The paired arms must use the same physical policy GPU.")
PYTHON
