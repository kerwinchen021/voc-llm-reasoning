#!/usr/bin/env bash
set -euo pipefail
cd "${VOC_STUDY_WORKSPACE:?Missing isolated workspace}"
export HF_HOME=/opt/voc-pilot/.cache/huggingface
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4
case "${VOC_GAIN_MODE:-study}" in
  study) output_root=outputs/gain-study-001; runtime_python=/opt/voc-pilot/.venv/bin/python; runtime_module=scripts.run_gain_study ;;
  extension) output_root=outputs/gain-extension-001; runtime_python=/opt/voc-pilot/.venv-vllm0112/bin/python; runtime_module=scripts.run_gain_extension ;;
  refinement) output_root=outputs/gain-refinement-001; runtime_python=/opt/voc-pilot/.venv-vllm0112/bin/python; runtime_module=scripts.run_gain_refinement ;;
  budget) output_root=outputs/budget-sweep-001; runtime_python=/opt/voc-pilot/.venv-vllm0112/bin/python; runtime_module=scripts.run_budget_sweep ;;
  budget_large) output_root=outputs/budget-large-001; runtime_python=/opt/voc-pilot/.venv-vllm0112/bin/python; runtime_module=scripts.run_budget_large ;;
  budget_supplement) output_root=outputs/budget-supplement-001; runtime_python=/opt/voc-pilot/.venv-vllm0112/bin/python; runtime_module=scripts.run_budget_supplement ;;
  *) exit 2 ;;
esac
python3 - <<'PY'
import os,subprocess,time
minutes=max(1,int((int(os.environ['VOC_DEADLINE_EPOCH'])-time.time())//60))
subprocess.run(['shutdown','-h','+'+str(minutes)],check=True)
PY
finish() {
  code=$?
  mkdir -p "$output_root"
  printf '%s\n' "$code" > "$output_root/exit_code.txt"
  date -u > "$output_root/finished_at.txt"
}
trap finish EXIT
"$runtime_python" -u -m "$runtime_module"
