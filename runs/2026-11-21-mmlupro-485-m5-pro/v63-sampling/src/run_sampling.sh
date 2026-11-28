#!/bin/sh
# v63 stochastic-reasoning grid, run beside v62 on the same GPU to fill it (user 11-28 00:54: keep the card ~80% busy until 14:00).
# Stages in order; a stage is skipped once the deadline has passed (no new stage after 13:30 ET = 18:30 UTC). Resumable.
set -u
cd "$(dirname "$0")"
sha256sum --quiet --check SHA256SUMS || exit 1
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
PY=${VOC_PYTHON:-/venv/main/bin/python}
OUT=$1; M6=$2; M17=$3
DEADLINE=$(date -u -d "2026-11-28 18:30" +%s)
stage() {  # name model think n batch
  [ "$(date -u +%s)" -lt "$DEADLINE" ] || { echo "skip $1 (deadline)"; return; }
  [ -f "$OUT/$1/DONE" ] && return
  echo "stage $1 start $(date -u -Is)"
  $PY sample_job.py "$2" "$OUT/$1" --think "$3" --n "$4" --batch "$5" || echo "stage $1 FAILED"
}
stage 06b_L256 "$M6"  256 1100 96
stage 17b_L256 "$M17" 256 1100 64
stage 06b_L512 "$M6"  512 1100 96
stage 06b_L128 "$M6"  128 1100 96
stage 17b_L512 "$M17" 512 1100 48
stage 17b_L128 "$M17" 128 1100 64
touch "$OUT/ALL_DONE"
