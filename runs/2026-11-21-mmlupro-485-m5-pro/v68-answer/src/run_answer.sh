#!/bin/sh
# v68: per-token exit inside the v60 answer (teacher-forced v60 tokens; forced boxed answer after every answer token).
set -u
cd "$(dirname "$0")"
sha256sum --quiet --check SHA256SUMS || exit 1
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${VOC_PYTHON:-/venv/main/bin/python}; OUT=$1; M=/workspace/voc/qwen3-0.6b
[ -f "$OUT/smoke/DONE" ] || $PY answer_job.py $M rows.jsonl "$OUT/smoke" --smoke --sub 32 || { echo "smoke failed"; exit 5; }
[ -f "$OUT/06b/DONE" ] || $PY answer_job.py $M rows.jsonl "$OUT/06b" --sub 128 || exit 6
touch "$OUT/ALL_DONE"
