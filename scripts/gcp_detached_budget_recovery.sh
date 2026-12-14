#!/usr/bin/env bash
# Run under a transient systemd unit: stdout belongs to a VM file, not SSH.
# Frozen inference workspace/executor are unchanged; every prior segment is kept.
set -euo pipefail
workspace=${1:?Missing frozen workspace}
origin=${2:?Missing immutable original run}
output=${3:?Missing new segment directory}
commit=${4:?Missing frozen recovery commit}
seconds=${5:?Missing remaining protected time}
shift 5
[[ $# -ge 1 && "$seconds" =~ ^[0-9]+$ && "$seconds" -ge 3600 ]]
cd "$workspace"
[[ "$(cat SOURCE_COMMIT)" == "$commit" && ! -e "$output" ]]
python=/opt/voc-pilot/.venv-vllm0112/bin/python
export PATH="$(dirname "$python"):$PATH" PYTHONPATH="$workspace"
export HF_HOME=/opt/voc-pilot/.cache/huggingface HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 VLLM_NO_USAGE_STATS=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
prior_args=(--prior-evaluation "$origin/evaluation")
segment_args=()
for previous in "$@";do
 [[ -f "$previous/manifest.json" ]]
 prior_args+=(--prior-evaluation "$previous")
 segment_args+=(--segment "$previous")
done
finish() {
 code=$?
 python3 - "$output" "$code" <<'PY'
import json,sys
from datetime import datetime,timezone
from pathlib import Path
p=Path(sys.argv[1]);p.parent.mkdir(parents=True,exist_ok=True)
record={'executor_exit_code':int(sys.argv[2]),'finished_at_utc':datetime.now(timezone.utc).isoformat(),
        'scope':'Detached wrapper exit, not the original disconnected SSH exit'}
with (p.parent/(p.name+'-detached-exit.json')).open('x') as handle:json.dump(record,handle,indent=2)
PY
}
trap finish EXIT
timeout -s INT -k 60 "$seconds" "$python" -u -m scripts.recover_budget_trial \
 --origin "$origin" "${prior_args[@]}" --output "$output" --recovery-commit "$commit"
"$python" -m scripts.assemble_recovered_budget --origin "$origin" \
 "${segment_args[@]}" --segment "$output" --output outputs/budget-large-001 \
 --original-wall-upper-s 9864.327178
secondary=$(mktemp -d /tmp/voc-detached-secondary-XXXXXX)
tar -xzf secondary-models.tar.gz -C "$secondary"
"$python" "$secondary/profile_source.py" \
 --states outputs/budget-large-001/evaluation/states.jsonl \
 --parent-plan outputs/budget-large-001/frozen-evaluation-plan.json \
 --aware "$secondary/controller.json" --blind "$secondary/budget-blind.json" \
 --output outputs/budget-large-001/secondary-full-budget --timeout 120
