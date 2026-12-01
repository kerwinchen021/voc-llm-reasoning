#!/bin/sh
# v67: full write-ups after every 32 thinking tokens on finished v65 traces: 0.6B questions 0..299 x 2 traces, then 1.7B
# questions 0..199 x 2 traces. Writes OUT/ALL_DONE.
set -u
cd "$(dirname "$0")"
sha256sum --quiet --check SHA256SUMS || exit 1
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" PYTHONPATH=. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${VOC_PYTHON:-/venv/main/bin/python}; OUT=$1; V=/workspace/voc/v65/out
[ -f $V/ALL_DONE ] || { echo "v65 not finished"; exit 3; }
[ -f "$OUT/smoke/DONE" ] || $PY writeup_job.py /workspace/voc/qwen3-0.6b $V/06b "$OUT/smoke" --smoke || { echo "smoke failed"; exit 5; }
[ -f "$OUT/06b/DONE" ] || $PY writeup_job.py /workspace/voc/qwen3-0.6b $V/06b "$OUT/06b" --nq 300 --wsub 64 || exit 6
[ -f "$OUT/17b/DONE" ] || $PY writeup_job.py /workspace/voc/qwen3-1.7b $V/17b "$OUT/17b" --nq 200 --wsub 48 --hsub 16 || exit 7
touch "$OUT/ALL_DONE"
