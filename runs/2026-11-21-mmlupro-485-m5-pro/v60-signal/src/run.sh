#!/bin/sh
# v60 + signal acquisition on Panfeng GPU1 only (GPU0 flagged).
set -eu
cd "$(dirname "$0")"
sha256sum --quiet --check SHA256SUMS
export PYTHONPATH="$PWD:$PWD/base"
export HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES=1
exec "${VOC_PYTHON:-/venv/main/bin/python}" run_v60_signal.py "$@"
