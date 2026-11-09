#!/usr/bin/env bash
set -euo pipefail
cd /opt/voc-pilot
sudo shutdown -h +80
run_root=outputs/repeat4-investment-001
[[ ! -e "$run_root" ]] || { echo 'Refuse to overwrite repeat-investment data.' >&2; exit 1; }
mkdir -p "$run_root"
trap 'code=$?; printf "%s\n" "$code" > "$run_root/exit_code.txt"; date -u > "$run_root/finished_at.txt"' EXIT
export HF_HOME=/opt/voc-pilot/.cache/huggingface
export OMP_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
source .venv/bin/activate
python -c 'import torch; assert torch.cuda.is_available(), "Refuse CPU fallback"'
sha256sum -c scripts/extend20_interventions.sha256
python -m unittest discover -s tests -q
timeout --signal=INT --kill-after=60s 70m python -u -m voc_controller extend \
  --config configs/controller_extend20.json \
  --parent artifacts/long20-v2-20261109/collection \
  --output "$run_root/collection"
python - "$run_root" <<'TRAIN'
import json,sys,time
from pathlib import Path
from voc_controller.__main__ import main
root=Path(sys.argv[1]); start=time.perf_counter()
main(['train','--input',str(root/'collection'),'--output',str(root/'controller')])
(root/'training_timing.json').write_text(json.dumps({'cpu_fit_wall_s':time.perf_counter()-start})+'\n')
TRAIN
# This command opens no test rollout or test summary file. It freezes choices first.
python -m voc_controller seal-choices --comparison outputs/compare30-001 \
  --model "$run_root/controller/model.json" --output "$run_root/secondary_choices"
echo 'REPEAT4_MODEL_AND_CHOICES_SEALED; test outcomes can now be unblinded.'
