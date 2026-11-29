#!/usr/bin/env bash
set -euo pipefail

if (( $# != 5 )); then
    echo 'Usage: run_task_shard.sh SHARD_ID VARIANT dev|holdout CANDIDATE_DIR CANDIDATE_SHA256' >&2
    exit 2
fi

shard=$1
variant=$2
split=$3
source_dir=$(cd -- "$(dirname -- "$0")/.." && pwd)
root=${WSP_RUNTIME_ROOT:-/content/lingbot_v1_wsp}
[[ $shard =~ ^panel_[0-9]{2}$ && $variant =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]]
tasks=$(python3 - "$source_dir/phase3/official_shards.json" "$shard" <<'PY'
import json
import sys
with open(sys.argv[1]) as stream:
    panel = json.load(stream)
assert panel['catalog_sha256'] == '41c62bd26184977bae45aee555edd0cc21de5cddf560c2595921fc23a1e3b551'
group, = (group for group in panel['shards'] if group['id'] == sys.argv[2])
print(','.join(group['tasks']))
PY
)

export WSP_PAIR_TASKS="$tasks" WSP_PAIR_PURPOSE=screening
export WSP_PANEL_EPISODES=${WSP_PANEL_EPISODES:-1}
export WSP_PANEL_ROOT=${WSP_PANEL_ROOT:-"$root/staging/runs/official_shards/$variant/$split/$shard"}
bash "$source_dir/phase3/run_task_panel.sh" "$variant" "$split" "$4" "$5"
