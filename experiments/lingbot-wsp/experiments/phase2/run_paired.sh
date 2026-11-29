#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "$0")" && pwd)
runner="$script_dir/paired_eval.py"
if [[ ${1:-} == compare || ${1:-} == catalog ]]; then
    exec python3 "$runner" "$@"
fi
if (( $# < 4 || $# > 5 )); then
    echo 'Usage: bash run_paired.sh VARIANT dev|holdout CHECKPOINT_DIR EXPECTED_SHA256 [EPISODES]' >&2
    echo '       bash run_paired.sh compare ORIGINAL_OUTPUT_DIR EDITED_OUTPUT_DIR [--require-all]' >&2
    echo '       bash run_paired.sh catalog --robotwin-root ROBOTWIN_ROOT' >&2
    echo 'WSP_PAIR_TASKS=all or comma-separated tasks; WSP_PAIR_ONLY_TASKS selects tasks to run within that plan.' >&2
    echo 'WSP_PAIR_PURPOSE=auto|screening|pilot|validation; one or two scenes per task are always screening.' >&2
    exit 2
fi
variant=$1
split=$2
checkpoint=$3
model_sha=$4
episodes=${5:-10}
[[ $variant =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ && $model_sha =~ ^[0-9a-f]{64}$ ]] || {
    echo 'Invalid variant or model SHA-256' >&2
    exit 2
}
extra=()
task_plan=${WSP_PAIR_TASKS:-click_bell}
extra+=(--tasks "$task_plan" --purpose "${WSP_PAIR_PURPOSE:-auto}")
if [[ -n ${WSP_PAIR_ONLY_TASKS:-} ]]; then extra+=(--only-tasks "$WSP_PAIR_ONLY_TASKS"); fi
case "$split" in
    dev)
        run_seed=${DEV_RUN_SEED:-0}
        if [[ ${WSP_SAVE_DEV_OBS:-0} == 1 ]]; then extra+=(--save-dev-observations); fi
        ;;
    holdout) run_seed=${HOLDOUT_RUN_SEED:-2} ;;
    *) echo 'Use dev or holdout' >&2; exit 2 ;;
esac

root=${WSP_RUNTIME_ROOT:-/content/lingbot_v1_wsp}
drive=${WSP_DRIVE_ROOT:-$root/staging}
if [[ ${WSP_STAGE_LOCAL:-1} == 1 ]]; then drive="$root/staging"; fi
phase1_runner=${WSP_PHASE1_RUNNER:-"$script_dir/../phase1/phase1_eval.py"}
if [[ ! -f $phase1_runner && -z ${WSP_PHASE1_RUNNER:-} ]]; then phase1_runner="$drive/phase1_eval.py"; fi
default_output="$drive/runs/paired_wsp_v1"
if [[ $task_plan == all ]]; then
    default_output="$drive/runs/paired_wsp_v1_all"
elif [[ $task_plan != click_bell ]]; then
    default_output="$drive/runs/paired_wsp_v1_tasks"
fi
output=${WSP_PAIR_OUTPUT_ROOT:-"$default_output"}/$split/$variant
port=${WSP_PAIR_PORT:-8023}
[[ -f $phase1_runner && -f "$checkpoint/model.safetensors" && -x "$root/vla/bin/python" && -x "$root/sim/bin/python" ]] || {
    echo 'Missing Phase 1 evaluator, model, or prepared policy/simulator environments' >&2
    exit 2
}
if [[ $drive == /content/drive/* && ${WSP_STAGE_LOCAL:-1} != 1 ]] && ! mountpoint -q /content/drive; then
    echo 'Mount the project Drive or select local staging' >&2
    exit 2
fi
mkdir -p "$output" "$root/xdg-runtime"
chmod 700 "$root/xdg-runtime"
export XDG_RUNTIME_DIR="$root/xdg-runtime"
if [[ -f "$root/graphics.env" ]]; then source "$root/graphics.env"; fi
if [[ -x /usr/local/cuda-12.8/bin/nvcc ]]; then
    export CUDA_HOME=/usr/local/cuda-12.8
    export PATH="$CUDA_HOME/bin:$PATH"
fi
export QWEN25_PATH="$root/Qwen2.5-VL-3B-Instruct"
export OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONHASHSEED=0
unset DISPLAY
stamp=$(date -u +%Y%m%dT%H%M%SZ)-$$
nvidia-smi --query-gpu=name,uuid,driver_version,memory.total --format=csv > "$output/gpu-$stamp.csv"
"$root/vla/bin/python" - "$port" <<'PY'
import socket
import sys
with socket.socket() as sock:
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", int(sys.argv[1])))
PY
common=(--lingbot-root "$root/lingbot-vla" --variant "$variant" --expected-sha "$model_sha" --port "$port")
"$root/vla/bin/python" -u "$runner" serve "${common[@]}" --checkpoint-dir "$checkpoint" > "$output/server-$stamp.log" 2>&1 &
server=$!
on_exit() {
    if kill -0 "$server" 2>/dev/null; then kill -TERM "$server" 2>/dev/null || true; fi
    wait "$server" 2>/dev/null || true
}
trap on_exit EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
deadline=$((SECONDS + 900))
while ! curl --fail --silent --max-time 2 "http://127.0.0.1:$port/healthz" >/dev/null; do
    if ! kill -0 "$server" 2>/dev/null || (( SECONDS >= deadline )); then
        tail -70 "$output/server-$stamp.log" >&2
        exit 1
    fi
    sleep 3
done
"$root/sim/bin/python" -u "$runner" eval "${common[@]}" --phase1-runner "$phase1_runner" \
    --robotwin-root "$root/RoboTwin" --output-dir "$output" --split "$split" --seed "$run_seed" \
    --episodes "$episodes" "${extra[@]}" 2>&1 | tee "$output/evaluation-$stamp.log"
