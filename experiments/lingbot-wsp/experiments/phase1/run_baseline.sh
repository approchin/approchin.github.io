#!/usr/bin/env bash
set -euo pipefail

ROOT=${WSP_RUNTIME_ROOT:-/content/lingbot_v1_wsp}
DRIVE=${WSP_DRIVE_ROOT:-$ROOT/staging}
if [[ ${WSP_STAGE_LOCAL:-1} == 1 ]]; then DRIVE="$ROOT/staging"; fi
SCRIPT_DIR=$(cd -- "$(dirname -- "$0")" && pwd)
MODE=${1:-baseline}
WEIGHT_REV=3e0c7c476bde3daaac00f79f3741a292a299f60a
case "$MODE" in
    smoke)
        PORT=8006
        OUTPUT="$DRIVE/runs/smoke_clean_unseen_seed1"
        TASKS=(click_bell)
        EPISODES=1
        SEED=1
        ;;
    baseline)
        PORT=8007
        OUTPUT="$DRIVE/runs/clean_unseen_seed0"
        TASKS=(click_bell hanging_mug open_microwave)
        EPISODES=10
        SEED=0
        ;;
    *) printf '%s\n' 'Usage: run_baseline.sh [smoke|baseline]' >&2; exit 2 ;;
esac

if [[ ${WSP_STAGE_LOCAL:-1} != 1 ]]; then
    [[ -d "$DRIVE" ]] && mountpoint -q /content/drive || { printf '%s\n' 'Set WSP_DRIVE_ROOT to a directory on mounted Google Drive, or use local staging.' >&2; exit 2; }
fi
[[ -x "$ROOT/vla/bin/python" && -x "$ROOT/sim/bin/python" && -f "$ROOT/model/model.safetensors" ]] || {
    printf '%s\n' 'Complete prepare_colab.sh first.' >&2
    exit 2
}

mkdir -p "$OUTPUT" "$ROOT/xdg-runtime"
chmod 700 "$ROOT/xdg-runtime"
export XDG_RUNTIME_DIR="$ROOT/xdg-runtime"
if [[ -f "$ROOT/graphics.env" ]]; then source "$ROOT/graphics.env"; fi
if [[ -x /usr/local/cuda-12.8/bin/nvcc ]]; then
    export CUDA_HOME=/usr/local/cuda-12.8
    export PATH="$CUDA_HOME/bin:$PATH"
fi
export QWEN25_PATH="$ROOT/Qwen2.5-VL-3B-Instruct"
export WSP_MODEL_PATH="$ROOT/model" WSP_POLICY_PORT="$PORT"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
unset DISPLAY

RUN_START=$(date -u +%Y%m%dT%H%M%SZ)
SERVER_LOG="$OUTPUT/policy-${RUN_START}.log"
CLIENT_LOG="$OUTPUT/evaluation-${RUN_START}.log"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv > "$OUTPUT/gpu-${RUN_START}.csv"
[[ "$(git -C "$ROOT/lingbot-vla" rev-parse HEAD)" == fbf10a91df806cb8a5807f8fe1052dc7c6d1d3ef ]]
cp "$DRIVE/weights/lingbot-vla-4b-posttrain-robotwin/$WEIGHT_REV/source.json" "$OUTPUT/model-source.json"
"$ROOT/vla/bin/python" - <<'PY'
import os
import socket

with socket.socket() as listener:
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(('127.0.0.1', int(os.environ['WSP_POLICY_PORT'])))
PY

# Use the release's QwenPiServer and WebSocket transport with the documented H50 BF16 defaults.
# Only bind its listener locally.
(
    cd "$ROOT/lingbot-vla"
    exec "$ROOT/vla/bin/python" -u - <<'PY'
import os
import torch
from deploy.lingbot_robotwin_policy_rep import QwenPiServer
from deploy.websocket_policy_server import WebsocketPolicyServer

policy = QwenPiServer(os.environ["WSP_MODEL_PATH"], use_length=50, chunk_ret=True)
torch.cuda.empty_cache()
print("Policy VRAM allocated in MiB:", round(torch.cuda.memory_allocated() / 2**20))
WebsocketPolicyServer(policy, host="127.0.0.1", port=int(os.environ["WSP_POLICY_PORT"])).serve_forever()
PY
) > "$SERVER_LOG" 2>&1 &
SERVER_PID=$!
cleanup() {
    if kill -0 "$SERVER_PID" 2>/dev/null; then kill -TERM "$SERVER_PID" 2>/dev/null || true; fi
    wait "$SERVER_PID" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

deadline=$((SECONDS + 900))
while ! curl --fail --silent --max-time 2 "http://127.0.0.1:$PORT/healthz" >/dev/null; do
    if ! kill -0 "$SERVER_PID" 2>/dev/null || (( SECONDS >= deadline )); then
        tail -60 "$SERVER_LOG"
        printf 'Policy startup failed. See %s\n' "$SERVER_LOG" >&2
        exit 1
    fi
    sleep 3
done

"$ROOT/sim/bin/python" -u "$SCRIPT_DIR/phase1_eval.py" \
    --lingbot-root "$ROOT/lingbot-vla" --robotwin-root "$ROOT/RoboTwin" \
    --checkpoint-revision "$WEIGHT_REV" --host 127.0.0.1 --port "$PORT" \
    --output-dir "$OUTPUT" --setting demo_clean --instruction-type unseen \
    --tasks "${TASKS[@]}" --episodes "$EPISODES" --seed "$SEED" 2>&1 | tee "$CLIENT_LOG"
