#!/usr/bin/env bash
set -euo pipefail
cd "${VOC_RESOURCE_WORKSPACE:?Missing isolated resource workspace}"
export PATH="/opt/voc-pilot/.venv-vllm0112/bin:$PATH"
export PYTHONPATH="$PWD" HF_HOME=/opt/voc-pilot/.cache/huggingface
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
unset HF_HUB_OFFLINE
python3 - <<'PY'
import os,subprocess,time
minutes=int((int(os.environ['VOC_DEADLINE_EPOCH'])-time.time())//60)
assert minutes>100,'Insufficient protected grid time'
subprocess.run(['shutdown','-h','+'+str(minutes)],check=True)
PY
finish() {
 code=$?
 mkdir -p outputs/resource-study-001
 printf '%s\n' "$code" > outputs/resource-study-001/exit_code.txt
 date -u > outputs/resource-study-001/finished_at.txt
}
trap finish EXIT
/opt/voc-pilot/.venv-vllm0112/bin/python -u -m scripts.run_resource_study
