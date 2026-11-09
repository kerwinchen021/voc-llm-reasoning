#!/usr/bin/env bash
# Reuse the already prepared private T4. No base-model training or package upgrade.
set -euo pipefail
cd /opt/voc-pilot
run_minutes=150
sudo shutdown -h +170
mkdir -p outputs
trap 'code=$?; printf "%s\n" "$code" > outputs/compare30-exit-code.txt; date -u > outputs/compare30-finished-at.txt' EXIT
export HF_HOME=/opt/voc-pilot/.cache/huggingface
export OMP_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
[[ -x .venv/bin/python ]] || { echo 'Existing inference environment missing; stop before reinstalling.' >&2; exit 1; }
source .venv/bin/activate
python -c 'import torch, transformers, datasets; print(torch.__version__, transformers.__version__); assert torch.cuda.is_available(), "Refuse CPU fallback"'
nvidia-smi
python -m unittest discover -s tests -q
[[ ! -e outputs/compare30-001 ]] || { echo 'Refuse to overwrite a comparison.' >&2; exit 1; }
timeout --signal=INT --kill-after=60s "${run_minutes}m" python -u -m voc_controller compare \
  --config configs/controller_compare30.json \
  --models artifacts/tradeoff-dev20-20261108/model-penalty-0.json \
           artifacts/tradeoff-dev20-20261108/model-penalty-0.1.json \
           artifacts/tradeoff-dev20-20261108/model-penalty-0.8.json \
  --output outputs/compare30-001
