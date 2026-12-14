#!/bin/sh
# v60 + signal acquisition on Panfeng (GPU index from CUDA_VISIBLE_DEVICES, default 0: single-GPU instance 62213873).
set -eu
cd "$(dirname "$0")"
sha256sum --quiet --check SHA256SUMS
export PYTHONPATH="$PWD:$PWD/base"
export HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
exec "${VOC_PYTHON:-/venv/main/bin/python}" run_v60_signal.py "$@"
