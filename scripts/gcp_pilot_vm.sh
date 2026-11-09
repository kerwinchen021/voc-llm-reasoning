#!/usr/bin/env bash
# Run on the dedicated VM only. Cloud-side max runtime remains the primary guard.
set -euo pipefail
cd /opt/voc-pilot
run_minutes=${VOC_RUN_MINUTES:-90}
[[ "$run_minutes" =~ ^[0-9]+$ && "$run_minutes" -le 150 ]] || exit 1
sudo shutdown -h +$((run_minutes+20))
mkdir -p outputs
pilot_config=${VOC_PILOT_CONFIG:-configs/controller_pilot.json}
data_output=${VOC_PILOT_OUTPUT:-outputs/pilot-001}
controller_output="outputs/controller-$(basename "$data_output")"
trap 'code=$?; printf "%s\n" "$code" > outputs/exit_code.txt; date -u > outputs/finished_at.txt' EXIT
export HF_HOME=/opt/voc-pilot/.cache/huggingface
export OMP_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
if [[ -x /opt/pytorch/bin/python ]]; then
  runtime_python=/opt/pytorch/bin/python
elif [[ -x /opt/conda/bin/python ]]; then
  runtime_python=/opt/conda/bin/python
else
  runtime_python=python3
fi
if ! "$runtime_python" -m venv --system-site-packages .venv; then
  apt-get update -q
  apt-get install -y python3-venv
  "$runtime_python" -m venv --system-site-packages .venv
fi
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install '.[hf]'
python -c 'import torch; print("torch", torch.__version__, "cuda", torch.cuda.is_available()); assert torch.cuda.is_available(), "Refuse CPU fallback on a paid GPU VM"'
nvidia-smi
python -m unittest discover -s tests -q
# Preserve a prior zero-rollout environment failure; never overwrite real samples.
python - "$data_output" <<'ARCHIVE'
import json, sys
from pathlib import Path
from datetime import datetime, timezone
path=Path(sys.argv[1])
if path.exists():
    manifest=json.loads((path/'manifest.json').read_text())
    assert manifest['status']=='complete_with_errors' and manifest['counts']['states']==0 and manifest['counts']['rollouts']==0, 'Existing samples must be reviewed before a new run'
    path.rename(path.with_name('pilot-env-failure-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')))
ARCHIVE
timeout --signal=INT --kill-after=60s "${run_minutes}m" python -u -m voc_controller collect --config "$pilot_config" --output "$data_output"
python -m voc_controller train --input "$data_output" --output "$controller_output"
python - "$data_output" <<'PY'
import json, sys
from pathlib import Path
rows = [json.loads(line) for line in (Path(sys.argv[1])/'rollouts.jsonl').read_text().splitlines()]
summary = {a: {'attempts': len(group), 'accuracy': sum(r['correct'] for r in group)/len(group),
                 'mean_incremental_generated_tokens': sum(r['cost']['generated_tokens'] for r in group)/len(group)}
           for a in sorted({r['action'] for r in rows}) if (group := [r for r in rows if r['action']==a])}
Path(sys.argv[1]+'_summary.json').write_text(json.dumps(summary, indent=2)+'\n')
print(json.dumps(summary, indent=2))
print('DEVELOPMENT PILOT ONLY: repeated rollouts/checkpoints are not independent test problems.')
PY
