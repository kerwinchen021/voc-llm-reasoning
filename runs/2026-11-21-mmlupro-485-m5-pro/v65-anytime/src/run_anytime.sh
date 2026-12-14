#!/bin/sh
# v65 anytime reasoning: smoke both models (tiny, ~2 min), then 0.6B and 1.7B full runs. Writes OUT/ALL_DONE.
set -u
cd "$(dirname "$0")"
sha256sum --quiet --check SHA256SUMS || exit 1
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${VOC_PYTHON:-/venv/main/bin/python}; OUT=$1
M6=/workspace/voc/qwen3-0.6b; M17=/workspace/voc/qwen3-1.7b
[ -f "$OUT/smoke06/DONE" ] || $PY anytime_job.py $M6 "$OUT/smoke06" --smoke || { echo "smoke 0.6B failed"; exit 5; }
[ -f "$OUT/smoke17/DONE" ] || $PY anytime_job.py $M17 "$OUT/smoke17" --smoke || { echo "smoke 1.7B failed"; exit 5; }
stage() {  # name model batch
  n=0
  while [ ! -f "$OUT/$1/DONE" ]; do
    echo "stage $1 start $(date -u -Is)"
    $PY anytime_job.py "$2" "$OUT/$1" --batch "$3" && break
    n=$((n + 1)); [ $n -lt 3 ] || { echo "stage $1 failed 3 times"; exit 6; }
    echo "stage $1 FAILED, retry in 120 s"; sleep 120
  done
}
stage 06b $M6 64
stage 17b $M17 48
touch "$OUT/ALL_DONE"
