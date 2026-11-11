#!/usr/bin/env bash
set -euo pipefail
cd "${VOC_BATCH_WORKSPACE:?Missing isolated joint-control workspace}"
export PATH="/opt/voc-pilot/.venv-vllm0112/bin:$PATH"
export PYTHONPATH="$PWD" HF_HOME=/opt/voc-pilot/.cache/huggingface
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export VLLM_NO_USAGE_STATS=1 HF_HUB_DISABLE_TELEMETRY=1
python3 - <<'PY'
import os,subprocess,time
minutes=int((int(os.environ['VOC_DEADLINE_EPOCH'])-time.time())//60)
assert minutes>100,'Insufficient protected joint-control time'
subprocess.run(['shutdown','-h','+'+str(minutes)],check=True)
PY
finish() {
 code=$?
 mkdir -p outputs/joint-voc-v2
 printf '%s\n' "$code" > outputs/joint-voc-v2/exit_code.txt
 date -u > outputs/joint-voc-v2/finished_at.txt
}
trap finish EXIT
/opt/voc-pilot/.venv-vllm0112/bin/python -u -m scripts.run_joint_v2
