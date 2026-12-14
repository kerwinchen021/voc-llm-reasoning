#!/bin/sh
# v66: per-token forced answers + free per-token states on 200 questions x 2 v65 traces (0.6B). Writes OUT/ALL_DONE.
set -u
cd "$(dirname "$0")"
sha256sum --quiet --check SHA256SUMS || exit 1
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${VOC_PYTHON:-/venv/main/bin/python}; OUT=$1; V=/workspace/voc/v65/out/06b; M6=/workspace/voc/qwen3-0.6b
[ -f "$OUT/smoke/DONE" ] || $PY token_job.py $M6 $V "$OUT/smoke" --smoke || { echo "smoke failed"; exit 5; }
$PY token_job.py $M6 $V "$OUT/06b" --nq 200 || exit 6
touch "$OUT/ALL_DONE"
