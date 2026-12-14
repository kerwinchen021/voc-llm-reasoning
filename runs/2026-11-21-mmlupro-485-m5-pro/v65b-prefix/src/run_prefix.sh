#!/bin/sh
# v65b: free per-step states (every 16 thinking tokens) on the finished v65 traces; prefill only. Writes OUT/ALL_DONE.
set -u
cd "$(dirname "$0")"
sha256sum --quiet --check SHA256SUMS || exit 1
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${VOC_PYTHON:-/venv/main/bin/python}; OUT=$1; V=/workspace/voc/v65/out
[ -f $V/ALL_DONE ] || { echo "v65 not finished"; exit 3; }
$PY prefix_job.py /workspace/voc/qwen3-0.6b $V/06b "$OUT/06b" 16 || exit 5
$PY prefix_job.py /workspace/voc/qwen3-1.7b $V/17b "$OUT/17b" 16 || exit 5
touch "$OUT/ALL_DONE"
