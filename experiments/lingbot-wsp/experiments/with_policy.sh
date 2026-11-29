#!/usr/bin/env bash
set -euo pipefail

if (( $# < 5 )); then
    echo 'Usage: with_policy.sh VARIANT CHECKPOINT_DIR MODEL_SHA256 PORT COMMAND [ARG ...]' >&2
    exit 2
fi
variant=$1
checkpoint=$2
sha=$3
port=$4
shift 4
source_dir=$(cd -- "$(dirname -- "$0")" && pwd)
root=${WSP_RUNTIME_ROOT:-/content/lingbot_v1_wsp}
vla="$root/vla/bin/python"
[[ $variant =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ && $sha =~ ^[0-9a-f]{64}$ ]]
[[ $port =~ ^[1-9][0-9]{0,4}$ && $port -le 65535 ]]
[[ -s "$checkpoint/model.safetensors" && -x "$vla" ]]
mkdir -p "$root/xdg-runtime" "$root/staging/logs"
chmod 700 "$root/xdg-runtime"
export XDG_RUNTIME_DIR="$root/xdg-runtime" PYTHONHASHSEED=0 PYTHONUNBUFFERED=1
export QWEN25_PATH="$root/Qwen2.5-VL-3B-Instruct" OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
if [[ -f "$root/graphics.env" ]]; then source "$root/graphics.env"; fi
if [[ -x /usr/local/cuda-12.8/bin/nvcc ]]; then
    export CUDA_HOME=/usr/local/cuda-12.8
    export PATH="$CUDA_HOME/bin:$PATH"
fi
unset DISPLAY
"$vla" - "$port" <<'PYTHON'
import socket
import sys

with socket.socket() as sock:
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", int(sys.argv[1])))
PYTHON
log="$root/staging/logs/policy-${variant}-${port}-$(date -u +%Y%m%dT%H%M%SZ)-$$.log"
"$vla" -u "$source_dir/phase2/paired_eval.py" serve --lingbot-root "$root/lingbot-vla" \
    --variant "$variant" --expected-sha "$sha" --checkpoint-dir "$checkpoint" --port "$port" > "$log" 2>&1 &
server=$!
export WSP_POLICY_PID="$server"
cleanup() {
    kill -TERM "$server" 2>/dev/null || true
    wait "$server" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
deadline=$((SECONDS + 900))
while ! curl -fsS --max-time 2 "http://127.0.0.1:$port/healthz" >/dev/null 2>&1; do
    if ! kill -0 "$server" 2>/dev/null || (( SECONDS >= deadline )); then
        tail -70 "$log" >&2
        exit 1
    fi
    sleep 3
done
"$@"
