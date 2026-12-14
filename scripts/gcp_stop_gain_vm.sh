#!/usr/bin/env bash
set -euo pipefail
cd "${VOC_BATCH_WORKSPACE:?Missing isolated workspace}"
export PATH="/opt/voc-pilot/.venv-vllm0112/bin:$PATH"
export PYTHONPATH="$PWD" HF_HOME=/opt/voc-pilot/.cache/huggingface
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p outputs/stop-gain-lora
finish() {
 code=$?
 trap - EXIT
 printf '%s\n' "$code" > outputs/stop-gain-lora/exit_code.txt
 date -u > outputs/stop-gain-lora/finished_at.txt
 tar -czf /var/tmp/voc-stop-gain-results.tar.gz -C "$PWD" outputs/stop-gain-lora
 chmod 644 /var/tmp/voc-stop-gain-results.tar.gz
 sha256sum /var/tmp/voc-stop-gain-results.tar.gz > /var/tmp/voc-stop-gain-results.sha256
 systemd-run --unit=voc-stop-gain-completed-stop --on-active=300s /sbin/poweroff
 exit "$code"
}
trap finish EXIT
python - <<'PY'
import os, subprocess, time
remaining = int(os.environ['VOC_DEADLINE_EPOCH'])-int(time.time())
assert 600 < remaining <= 1760
subprocess.run(['systemd-run','--unit=voc-stop-gain-deadline','--on-active='+str(remaining+240)+'s','/sbin/poweroff'],check=True)
PY
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader > outputs/stop-gain-lora/hardware.txt
cp EXECUTION_PLAN.json outputs/stop-gain-lora/EXECUTION_PLAN.json
python -u -m scripts.stop_gain_lora 2>&1 | tee outputs/stop-gain-lora/training.log
