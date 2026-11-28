#!/bin/sh
# v63: sample 0.6B then 1.7B (model dirs as args). Writes <out>/<tag>/...; ALL_DONE when both finished.
set -eu
cd "$(dirname "$0")"
sha256sum --quiet --check SHA256SUMS
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
PY=${VOC_PYTHON:-/venv/main/bin/python}
OUT=$1; M6=$2; M17=$3; shift 3
$PY sample_job.py "$M6" "$OUT/06b" "$@"
$PY sample_job.py "$M17" "$OUT/17b" "$@"
touch "$OUT/ALL_DONE"
