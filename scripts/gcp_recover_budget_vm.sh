#!/usr/bin/env bash
set -euo pipefail
cd "${VOC_RECOVERY_WORKSPACE:?Missing isolated recovery workspace}"
origin=${VOC_RECOVERY_ORIGIN:?Missing immutable actor results}
python=/opt/voc-pilot/.venv-vllm0112/bin/python
export PATH="$(dirname "$python"):$PATH"
export PYTHONPATH="$PWD"
export HF_HOME=/opt/voc-pilot/.cache/huggingface
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 VLLM_NO_USAGE_STATS=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
seconds=$(python3 - <<'PY'
import os,subprocess,time
left=int(os.environ['VOC_DEADLINE_EPOCH'])-time.time()
assert left>9000,'Insufficient protected recovery time'
subprocess.run(['shutdown','-h','+'+str(max(1,int(left//60)))],check=True,capture_output=True)
print(int(left)-300)
PY
)
timeout -s INT -k 60 "$seconds" "$python" -u -m scripts.recover_budget_trial \
 --origin "$origin" --prior-evaluation "$origin/evaluation" \
 --output outputs/recovery-segment-001 --recovery-commit "$VOC_RECOVERY_COMMIT"
"$python" -m scripts.assemble_recovered_budget --origin "$origin" \
 --segment outputs/recovery-segment-001 --output outputs/budget-large-001 \
 --original-wall-upper-s 9864.327178
# Same-VM CPU replay uses the already sealed D source and weights. Its original
# partial replay stays in the original actor directory, unchanged.
secondary=$(mktemp -d /tmp/voc-recovery-secondary-XXXXXX)
tar -xzf secondary-models.tar.gz -C "$secondary"
"$python" "$secondary/profile_source.py" \
 --states outputs/budget-large-001/evaluation/states.jsonl \
 --parent-plan outputs/budget-large-001/frozen-evaluation-plan.json \
 --aware "$secondary/controller.json" \
 --blind "$secondary/budget-blind.json" \
 --output outputs/budget-large-001/secondary-full-budget --timeout 120
