#!/usr/bin/env bash
set -euo pipefail

root=${WSP_RUNTIME_ROOT:-/content/lingbot_v1_wsp}
atlas="$root/failure_atlas"
source_path=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
sim="$root/sim/bin/python"
test -s "$atlas/official_baseline_receipt.json"
mkdir -p "$atlas/runs"

if [[ -f "$root/graphics.env" ]]; then source "$root/graphics.env"; fi
export XDG_RUNTIME_DIR="$root/xdg-runtime" PYTHONHASHSEED=0 OMP_NUM_THREADS=4
if [[ -x /usr/local/cuda-12.8/bin/nvcc ]]; then
    export CUDA_HOME=/usr/local/cuda-12.8
    export PATH="$CUDA_HOME/bin:$PATH"
fi
unset DISPLAY

nvidia-smi --query-gpu=timestamp,uuid,memory.used,memory.free,utilization.gpu --format=csv,nounits -l 5 \
    >> "$atlas/pilot_resource.csv" 2>&1 &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
printf '%s atlas pilot started\n' "$(date -u +%FT%TZ)"
run_to() {
    local task=$1 target=$2 result=$atlas/runs/$1 count remaining
    count=$(
        "$sim" - "$result" "$task" <<'PY'
from pathlib import Path
import sys
root, task = Path(sys.argv[1]), sys.argv[2]
print(sum(1 for _ in (root / task / "rollouts").glob("*/episode.json")))
PY
    )
    remaining=$((target - count))
    if (( remaining <= 0 )); then return 0; fi
    printf '%s %s invocation %s to %s\n' "$(date -u +%FT%TZ)" "$task" "$count" "$target"
    "$sim" -u "$source_path/run_baseline.py" --lingbot-root "$root/lingbot-vla" --robotwin-root "$root/RoboTwin" \
        --output-dir "$result" --task "$task" --max-new "$remaining" --port 8040 || return "$?"
    printf '%s %s committed through %s\n' "$(date -u +%FT%TZ)" "$task" "$target"
}

# Restarting the same task after one commit exercises the normal resume entry point.
pending=0
run_to click_bell 1 || pending=1
run_to click_bell 2 || pending=1
run_to open_microwave 2 || pending=1
run_to stack_bowls_three 2 || pending=1
printf '%s atlas pilot ended, incomplete=%s\n' "$(date -u +%FT%TZ)" "$pending"
exit "$pending"
