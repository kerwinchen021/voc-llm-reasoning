#!/bin/sh
# v66c: per-token forced answers + free per-token states on the finished v65 traces:
# Qwen3-1.7B first 200 questions x 2 traces, then Qwen3-0.6B questions 200..499 x 2 traces. Writes OUT/ALL_DONE.
set -u
cd "$(dirname "$0")"
sha256sum --quiet --check SHA256SUMS || exit 1
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${VOC_PYTHON:-/venv/main/bin/python}; OUT=$1; V=/workspace/voc/v65/out
[ -f $V/ALL_DONE ] || { echo "v65 not finished"; exit 3; }
[ -f "$OUT/smoke17/DONE" ] || $PY token_job.py /workspace/voc/qwen3-1.7b $V/17b "$OUT/smoke17" --smoke --sub 48 || { echo "smoke failed"; exit 5; }
[ -f "$OUT/17b/DONE" ] || $PY token_job.py /workspace/voc/qwen3-1.7b $V/17b "$OUT/17b" --nq 200 --sub 48 || exit 6
[ -f "$OUT/06b_more/DONE" ] || $PY token_job.py /workspace/voc/qwen3-0.6b $V/06b "$OUT/06b_more" --skip 200 --nq 300 || exit 7
touch "$OUT/ALL_DONE"
