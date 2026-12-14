#!/bin/sh
# v63c: faster sampler (cheap box stop, batch regrows, forced short answer when the answer budget runs out) for the
# remaining v63 grid stages, in its own output dir, running beside the old v63b job (which finishes 06b_L256 only:
# its deadline stops it from starting new stages). When v63b is done, add forced answers to its rows. No new stage after 22:00 ET 11-29.
set -u
cd "$(dirname "$0")"
sha256sum --quiet --check SHA256SUMS || exit 1
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${VOC_PYTHON:-/venv/main/bin/python}
OUT=$1; M6=$2; M17=$3
DEADLINE=$(date -u -d "2026-11-30 03:00" +%s)
stage() {  # name model think batch
  while [ ! -f "$OUT/$1/DONE" ]; do
    [ "$(date -u +%s)" -lt "$DEADLINE" ] || { echo "skip $1 (deadline)"; return; }
    echo "stage $1 start $(date -u -Is)"
    $PY sample_job.py "$2" "$OUT/$1" --think "$3" --n 1100 --batch "$4" && break
    echo "stage $1 FAILED, retry in 300 s"; sleep 300
  done
}
# 0.6B/L256: finish T=0.6 and T=1.0 in place (v63b was stopped early 11-28 17:40 ET; its rows are resumed, not redone)
while [ ! -f /workspace/voc/v63b/out/06b_L256/DONE ] && [ "$(date -u +%s)" -lt "$DEADLINE" ]; do
  $PY sample_job.py "$M6" /workspace/voc/v63b/out/06b_L256 --think 256 --n 1100 --batch 96 && break; sleep 300; done
stage 17b_L256 "$M17" 256 64
stage 06b_L512 "$M6"  512 64
stage 06b_L128 "$M6"  128 96
stage 17b_L512 "$M17" 512 48
stage 17b_L128 "$M17" 128 64
$PY finalize.py "$M6" /workspace/voc/v63b/out/06b_L256 || true
touch "$OUT/ALL_DONE"
