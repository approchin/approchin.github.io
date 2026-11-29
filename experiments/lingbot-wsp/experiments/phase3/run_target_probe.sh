#!/usr/bin/env bash
set -euo pipefail

if (( $# != 3 )); then
    echo 'Usage: run_target_probe.sh VARIANT CANDIDATE_DIR CANDIDATE_SHA256' >&2
    exit 2
fi

root=${WSP_RUNTIME_ROOT:-/content/lingbot_v1_wsp}
source_dir=$(cd -- "$(dirname -- "$0")/.." && pwd)
export WSP_PHASE1_RUNNER="$source_dir/phase3/task_probe_signals.py"
export WSP_SIGNALS_BASE_PHASE1="$source_dir/phase1/phase1_eval.py"
export WSP_PAIR_TASKS=${WSP_PAIR_TASKS:-hanging_mug,open_microwave}
export WSP_SAVE_DEV_OBS=1
export WSP_PAIR_PURPOSE=pilot
export WSP_PANEL_EPISODES=${WSP_PANEL_EPISODES:-4}
export WSP_PANEL_ROOT=${WSP_PANEL_ROOT:-"$root/staging/runs/physics_probe_$1"}

bash "$source_dir/phase3/run_task_panel.sh" "$1" dev "$2" "$3"

for variant in original "$1"; do
    "$root/sim/bin/python" "$WSP_PHASE1_RUNNER" summarize "$WSP_PANEL_ROOT/dev/$variant" \
      > "$WSP_PANEL_ROOT/${variant}_physics.json"
done

export QWEN25_PATH="$root/Qwen2.5-VL-3B-Instruct"
for task in hanging_mug open_microwave; do
    if [[ ,$WSP_PAIR_TASKS, == *,$task,* && ! -f "$WSP_PANEL_ROOT/replay_$task/summary.json" ]]; then
        if "$root/vla/bin/python" "$source_dir/phase3/replay_task_probe.py" --task "$task" \
          --dev-run "$WSP_PANEL_ROOT/dev/original" --lingbot-root "$root/lingbot-vla" \
          --checkpoint-dir "$root/model" --candidate-dir "$2" --output-dir "$WSP_PANEL_ROOT/replay_$task"; then
            printf '%s replay verified\n' "$task"
        else
            printf '%s replay unavailable, physical evaluation is preserved\n' "$task" >&2
        fi
    fi
done
