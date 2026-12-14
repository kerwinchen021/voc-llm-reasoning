#!/bin/sh
# v69: Original70-style arithmetic VERIFY at answer tokens of the v60 rows; continuation after the checker feedback.
set -u
cd "$(dirname "$0")"
sha256sum --quiet --check SHA256SUMS || exit 1
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${VOC_PYTHON:-/venv/main/bin/python}; OUT=$1; M=/workspace/voc/qwen3-0.6b
[ -f "$OUT/smoke/DONE" ] || $PY verify_job.py $M rows.jsonl "$OUT/smoke" --smoke --bs 8 || { echo "smoke failed"; exit 5; }
[ -f "$OUT/06b/DONE" ] || $PY verify_job.py $M rows.jsonl "$OUT/06b" --bs 24 || exit 6
[ -f "$OUT/06b_nofeed/DONE" ] || $PY verify_job.py $M rows.jsonl "$OUT/06b_nofeed" --bs 24 --nofeed || exit 7
touch "$OUT/ALL_DONE"
