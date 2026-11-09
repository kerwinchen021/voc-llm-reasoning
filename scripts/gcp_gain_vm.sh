#!/usr/bin/env bash
set -euo pipefail
cd "${VOC_STUDY_WORKSPACE:?Missing isolated workspace}"
export HF_HOME=/opt/voc-pilot/.cache/huggingface
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4
python3 - <<'PY'
import os,subprocess,time
minutes=max(1,int((int(os.environ['VOC_DEADLINE_EPOCH'])-time.time())//60))
subprocess.run(['shutdown','-h','+'+str(minutes)],check=True)
PY
finish() {
  code=$?
  mkdir -p outputs/gain-study-001
  printf '%s\n' "$code" > outputs/gain-study-001/exit_code.txt
  date -u > outputs/gain-study-001/finished_at.txt
}
trap finish EXIT
/opt/voc-pilot/.venv/bin/python -u -m scripts.run_gain_study
