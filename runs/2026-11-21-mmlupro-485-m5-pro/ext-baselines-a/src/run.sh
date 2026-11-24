#!/bin/sh
# ext-baselines-A: training-free external baselines (probe replay + NoThinking). GPU index from env, default 0.
set -eu
cd "$(dirname "$0")"
sha256sum --quiet --check SHA256SUMS
export PYTHONPATH="$PWD:$PWD/base"
export HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
exec "${VOC_PYTHON:-/venv/main/bin/python}" run_external.py "$@"
