#!/usr/bin/env bash
set -euo pipefail
cd /opt/voc-pilot
repeat_target=${VOC_REPEAT_TARGET:-4}
run_minutes=${VOC_RUN_MINUTES:-70}
guest_minutes=${VOC_GUEST_MINUTES:-80}
[[ "$repeat_target" == 3 || "$repeat_target" == 4 ]] || exit 1
[[ "$run_minutes" =~ ^[0-9]+$ && "$run_minutes" -le 70 ]] || exit 1
[[ "$guest_minutes" =~ ^[0-9]+$ && "$guest_minutes" -le 85 ]] || exit 1
sudo shutdown -h +"$guest_minutes"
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
extension_config=configs/controller_extend20.json
[[ "$repeat_target" == 4 ]] || extension_config=configs/controller_extend20_r3.json
printf '%s\n' "$repeat_target" > "$run_root/target_repeats.txt"
timeout --signal=INT --kill-after=60s "${run_minutes}m" python -u -m voc_controller extend \
  --config "$extension_config" \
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
echo 'REPEAT_INVESTMENT_MODEL_AND_CHOICES_SEALED; test outcomes can now be unblinded.'
