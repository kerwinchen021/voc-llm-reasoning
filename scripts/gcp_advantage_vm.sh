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
assert 3600<seconds<=25200,'Invalid protected time'
subprocess.run(['systemd-run','--unit=voc-advantage-deadline','--on-active='+str(seconds)+'s','/sbin/poweroff'],check=True)
PY
finish() {
 code=$?
 trap - EXIT
 mkdir -p outputs/advantage-voc
 printf '%s\n' "$code" > outputs/advantage-voc/exit_code.txt
 date -u > outputs/advantage-voc/finished_at.txt
 # Archive locally even if SSH disappears. Completion idle is bounded to five
 # minutes independently of the client and the allocation's provider deadline.
 tar -czf /var/tmp/voc-advantage-results.tar.gz -C "$PWD" outputs/advantage-voc
 chmod 644 /var/tmp/voc-advantage-results.tar.gz
 sha256sum /var/tmp/voc-advantage-results.tar.gz > /var/tmp/voc-advantage-results.sha256
 systemd-run --unit=voc-advantage-completed-stop --on-active=300s /sbin/poweroff
 exit "$code"
}
trap finish EXIT
/opt/voc-pilot/.venv-vllm0112/bin/python -u -m scripts.run_advantage_voc
