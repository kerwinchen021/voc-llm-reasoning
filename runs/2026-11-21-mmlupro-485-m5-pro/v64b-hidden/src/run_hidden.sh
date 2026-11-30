#!/bin/sh
# v64b: hidden states for the 1.7B stages finished after v64 (L512, L128). Writes OUT/ALL_DONE.
set -u
cd "$(dirname "$0")"
sha256sum --quiet --check SHA256SUMS || exit 1
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${VOC_PYTHON:-/venv/main/bin/python}; OUT=$1; C=/workspace/voc/v63c/out
S17=""; for s in $C/17b_L512 $C/17b_L128; do [ -f $s/DONE ] && S17="$S17 $s"; done
[ -n "$S17" ] || exit 3
$PY hidden_job.py /workspace/voc/qwen3-1.7b $OUT $S17 && touch $OUT/ALL_DONE
