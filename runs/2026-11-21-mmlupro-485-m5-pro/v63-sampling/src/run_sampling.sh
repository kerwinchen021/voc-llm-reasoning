#!/bin/sh
# v63 stochastic-reasoning grid (resubmitted 11-28 07:50 ET after all stages hit CUDA OOM while sharing the GPU).
# OOM-adaptive batches inside sample_job.py; a stage that still fails is retried after 5 min. No new stage after 17:00 ET.
set -u
cd "$(dirname "$0")"
sha256sum --quiet --check SHA256SUMS || exit 1
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${VOC_PYTHON:-/venv/main/bin/python}
OUT=$1; M6=$2; M17=$3
DEADLINE=$(date -u -d "2026-11-28 22:00" +%s)
stage() {  # name model think batch
  while [ ! -f "$OUT/$1/DONE" ]; do
    [ "$(date -u +%s)" -lt "$DEADLINE" ] || { echo "skip $1 (deadline)"; return; }
    echo "stage $1 start $(date -u -Is)"
    $PY sample_job.py "$2" "$OUT/$1" --think "$3" --n 1100 --batch "$4" && break
    echo "stage $1 FAILED, retry in 300 s"; sleep 300
  done
}
stage 06b_L256 "$M6"  256 32
stage 17b_L256 "$M17" 256 24
stage 06b_L512 "$M6"  512 24
stage 06b_L128 "$M6"  128 32
stage 17b_L512 "$M17" 512 16
stage 17b_L128 "$M17" 128 24
touch "$OUT/ALL_DONE"
