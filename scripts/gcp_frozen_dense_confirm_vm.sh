#!/usr/bin/env bash
set -euo pipefail
cd "${VOC_BATCH_WORKSPACE:?Missing isolated workspace}"
export PATH="/opt/voc-pilot/.venv-vllm0112/bin:$PATH"
export PYTHONPATH="$PWD" HF_HOME=/opt/voc-pilot/.cache/huggingface
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export VLLM_NO_USAGE_STATS=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python3 - <<'PY'
import os,subprocess,time
seconds=int(os.environ['VOC_DEADLINE_EPOCH'])-int(time.time())
assert 3600<seconds<=10000
subprocess.run(['systemd-run','--unit=voc-frozen-confirm-deadline','--on-active='+str(seconds)+'s','/sbin/poweroff'],check=True)
PY
finish() {
 code=$?
 trap - EXIT
 mkdir -p outputs/frozen-dense-confirm
 printf '%s\n' "$code" > outputs/frozen-dense-confirm/exit_code.txt
 date -u > outputs/frozen-dense-confirm/finished_at.txt
 tar -czf /var/tmp/voc-frozen-confirm-results.tar.gz -C "$PWD" outputs/frozen-dense-confirm
 chmod 644 /var/tmp/voc-frozen-confirm-results.tar.gz
 sha256sum /var/tmp/voc-frozen-confirm-results.tar.gz > /var/tmp/voc-frozen-confirm-results.sha256
 systemd-run --unit=voc-frozen-confirm-completed-stop --on-active=300s /sbin/poweroff
 exit "$code"
}
trap finish EXIT
python -u -m scripts.run_frozen_dense_confirmation
