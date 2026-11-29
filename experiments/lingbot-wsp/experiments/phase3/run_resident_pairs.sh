#!/usr/bin/env bash
set -euo pipefail

if (( $# != 5 )); then
    echo 'Usage: run_resident_pairs.sh VARIANT CANDIDATE_SHA dev|holdout EPISODES TASK[,TASK...]' >&2
    exit 2
fi
variant=$1
candidate_sha=$2
split=$3
episodes=$4
[[ $variant =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ && $variant != original ]]
[[ $candidate_sha =~ ^[0-9a-f]{64}$ && $episodes =~ ^[1-9][0-9]*$ ]]
[[ $split == dev || $split == holdout ]]
[[ $5 =~ ^[a-z0-9_]+(,[a-z0-9_]+)*$ ]]
IFS=',' read -ra tasks <<< "$5"

root=${WSP_RUNTIME_ROOT:-/content/lingbot_v1_wsp}
source_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
out=${WSP_PANEL_ROOT:?Set the output directory for this paired panel}
baseline_root=${WSP_BASELINE_PANEL_ROOT:-}
original_port=${WSP_PANEL_ORIGINAL_PORT:-8040}
edited_port=${WSP_PANEL_CANDIDATE_PORT:-8041}
seed=${WSP_PAIR_SEED:-0}
purpose=${WSP_PAIR_PURPOSE:-auto}
if [[ ! $seed =~ ^(0|[1-9][0-9]*)$ ]] ||
   [[ $split == dev && $seed -gt 1 ]] || [[ $split == holdout && $seed -lt 2 ]]; then
    echo 'Development uses run seed 0 or 1. Holdout uses run seed 2 or higher.' >&2
    exit 2
fi
sim="$root/sim/bin/python"
runner="$source_dir/phase2/paired_eval.py"
original_sha=12153da33b2712d1e17a35a334596f205bb95b6dcd6ad8725ef5d27d6d968752

if [[ -f "$root/graphics.env" ]]; then source "$root/graphics.env"; fi
export XDG_RUNTIME_DIR="$root/xdg-runtime" OMP_NUM_THREADS=4 PYTHONHASHSEED=0
if [[ -x /usr/local/cuda-12.8/bin/nvcc ]]; then
    export CUDA_HOME=/usr/local/cuda-12.8
    export PATH="$CUDA_HOME/bin:$PATH"
fi
unset DISPLAY
for port in "$original_port" "$edited_port"; do
    curl --silent --show-error --fail --max-time 8 "http://127.0.0.1:$port/healthz" >/dev/null
done

run_arm() {
    local task=$1 arm=$2 sha=$3 port=$4 result=$5
    local phase1="$source_dir/phase1/phase1_eval.py"
    local -a observations=()
    if [[ $split == dev && ${WSP_SAVE_DEV_OBS:-0} == 1 ]]; then
        observations+=(--save-dev-observations)
    fi
    if [[ $split == dev && ${WSP_TASK_PROBES:-0} == 1 && $task =~ ^(hanging_mug|open_microwave)$ ]]; then
        export WSP_SIGNALS_BASE_PHASE1="$phase1"
        phase1="$source_dir/phase3/task_probe_signals.py"
    fi
    mkdir -p "$result" || return
    nvidia-smi --query-gpu=uuid,name,driver_version --format=csv,noheader > "$result/simulator_gpu.csv" || return
    "$sim" -u "$runner" eval --lingbot-root "$root/lingbot-vla" --variant "$arm" --expected-sha "$sha" \
        --port "$port" --tasks "$task" --output-dir "$result" --purpose "$purpose" --split "$split" \
        --episodes "$episodes" --seed "$seed" --phase1-runner "$phase1" --robotwin-root "$root/RoboTwin" \
        "${observations[@]}" > "$result/console.log" 2>&1
}

failed=0
for task in "${tasks[@]}"; do
    target="$out/$task"
    original="$target/$split/original"
    edited="$target/$split/$variant"
    archived=("$split" paired_comparison.json paired_record.json)
    if [[ -d "$target/precheck" ]]; then archived+=(precheck); fi
    if [[ -n $baseline_root ]]; then
        original="$baseline_root/$task/$split/original"
        [[ -s "$original/run.json" && -s "$original/summary.json" ]] || {
            printf '%s original archive unavailable for %s\n' "$(date -u +%FT%TZ)" "$task" >&2
            failed=1
            continue
        }
        archived+=(original_reference.json)
        if [[ $episodes == 1 && ! -e "$edited/run.json" ]]; then
            if ! "$sim" - "$original" "$edited" "$task" "$seed" <<'PY'
import json
from pathlib import Path
import shutil
import sys

original, edited = map(Path, sys.argv[1:3])
task, seed = sys.argv[3], int(sys.argv[4])
receipt = original / task / "resume.json"
state = json.loads(receipt.read_text())
episode_path, = (original / task / "rollouts").glob("*/episode.json")
episode = json.loads(episode_path.read_text())
if (state["episode_index"] != 0 or state["requested_seed"] != (seed + 1) * 100000
        or state["candidate_seed"] != episode["actual_seed"]):
    raise ValueError("The original expert receipt does not match the single benchmark scene")
destination = edited / task
destination.mkdir(parents=True, exist_ok=True)
shutil.copyfile(receipt, destination / "resume.json")
PY
            then
                printf '%s original expert receipt unavailable for %s\n' "$(date -u +%FT%TZ)" "$task" >&2
                failed=1
                continue
            fi
        fi
    fi
    printf '%s %s started\n' "$(date -u +%FT%TZ)" "$task"
    if { [[ -n $baseline_root ]] || run_arm "$task" original "$original_sha" "$original_port" "$original"; } &&
       run_arm "$task" "$variant" "$candidate_sha" "$edited_port" "$edited" &&
       cmp "$original/simulator_gpu.csv" "$edited/simulator_gpu.csv" &&
       "$sim" "$runner" compare "$original" "$edited" > "$target/paired_comparison.json.part"; then
        mv "$target/paired_comparison.json.part" "$target/paired_comparison.json"
        "$sim" "$source_dir/phase3/aggregate_shards.py" pack "$target/paired_comparison.json" \
            --original-run "$original" --edited-run "$edited" --output "$target/paired_record.json"
        if [[ -n $baseline_root ]]; then
            "$sim" - "$original" "$target/original_reference.json" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

original, output = map(Path, sys.argv[1:])
receipt = Path(original.parents[1], "paired_record.json")
report = {"source_run": str(original), "run_json_sha256": hashlib.sha256((original / "run.json").read_bytes()).hexdigest()}
if receipt.exists():
    report["source_paired_record_sha256"] = hashlib.sha256(receipt.read_bytes()).hexdigest()
output.write_text(json.dumps(report, indent=2) + "\n")
PY
        fi
        tar -C "$target" -czf "$target/pair.tgz.part" "${archived[@]}"
        mv "$target/pair.tgz.part" "$target/pair.tgz"
        printf '%s %s archived\n' "$(date -u +%FT%TZ)" "$task"
    else
        failed=1
        printf '%s %s incomplete\n' "$(date -u +%FT%TZ)" "$task" >&2
    fi
done
exit "$failed"
