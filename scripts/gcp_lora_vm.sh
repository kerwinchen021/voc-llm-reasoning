#!/usr/bin/env bash
set -euo pipefail
cd "${VOC_BATCH_WORKSPACE:?Missing isolated LoRA workspace}"
export PATH="/opt/voc-pilot/.venv-vllm0112/bin:$PATH"
export PYTHONPATH="$PWD" HF_HOME=/opt/voc-pilot/.cache/huggingface
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export VLLM_NO_USAGE_STATS=1 HF_HUB_DISABLE_TELEMETRY=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python3 - <<'PY'
import os,subprocess,time
minutes=int((int(os.environ['VOC_DEADLINE_EPOCH'])-time.time())//60)
assert 90<minutes<=170,'Insufficient or excessive protected LoRA time'
subprocess.run(['shutdown','-h','+'+str(minutes)],check=True)
PY
finish() {
 code=$?
 mkdir -p outputs/lora-voc-study
 printf '%s\n' "$code" > outputs/lora-voc-study/exit_code.txt
 date -u > outputs/lora-voc-study/finished_at.txt
}
trap finish EXIT
/opt/voc-pilot/.venv-vllm0112/bin/python -u -m scripts.run_lora_study
