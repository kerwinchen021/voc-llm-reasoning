#!/bin/sh
# Signal acquisition on the Panfeng instance. GPU0 is flagged faulty (queue 2026-11-23 01:21 ET); use GPU1 only.
set -eu
cd "$(dirname "$0")"
sha256sum --quiet --check SHA256SUMS
export PYTHONPATH="$PWD:$PWD/base"
export HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES=1
exec "${VOC_PYTHON:-/venv/main/bin/python}" run_signal_acquisition.py "$@"
