#!/bin/sh
# v64: hidden states for all finished v63 stages (0.6B stages with 0.6B, 1.7B stages with 1.7B). Writes OUT/ALL_DONE.
set -u
cd "$(dirname "$0")"
sha256sum --quiet --check SHA256SUMS || exit 1
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${VOC_PYTHON:-/venv/main/bin/python}; OUT=$1
B=/workspace/voc/v63b/out; C=/workspace/voc/v63c/out
S6=""; for s in $B/06b_L256 $C/06b_L128 $C/06b_L512; do [ -d $s ] && S6="$S6 $s"; done
S17=""; for s in $C/17b_L256 $C/17b_L512 $C/17b_L128; do [ -f $s/DONE ] && S17="$S17 $s"; done
$PY hidden_job.py /workspace/voc/qwen3-0.6b $OUT $S6 && $PY hidden_job.py /workspace/voc/qwen3-1.7b $OUT $S17 && touch $OUT/ALL_DONE
