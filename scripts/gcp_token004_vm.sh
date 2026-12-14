#!/usr/bin/env bash
set -euo pipefail
cd "${VOC_BATCH_WORKSPACE:?missing workspace}"
export PATH="/opt/voc-pilot/.venv-vllm0112/bin:$PATH" PYTHONPATH="$PWD"
export HF_HOME=/opt/voc-pilot/.cache/huggingface HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_NO_USAGE_STATS=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
runner=scripts.measure_token004
case "$VOC_PHASE" in
  development) phases=(cal64 dev64) ;;
  confirmation) phases=(test512 repeat128) ;;
  quality-speed) phases=(eager-first graph-all eager-last); runner=scripts.measure_quality_speed ;;
  stable-speed) phases=(eager-first graph-all eager-last); runner=scripts.stable_quality_speed ;;
  sequential) phases=(sequential); runner=scripts.measure_sequential_stopping ;;
  flip) phases=(flip); runner=scripts.measure_paired_flip ;;
  *) exit 2 ;;
esac
mkdir -p outputs/token004-study
python - <<'PY'
import os,subprocess,time
left=int(os.environ['VOC_DEADLINE_EPOCH'])-int(time.time())
if left<180:raise SystemExit('Insufficient protected time')
subprocess.run(['systemd-run','--unit=voc-token004-hard-stop','--on-active='+str(left)+'s','/sbin/poweroff'],check=True)
PY
finish() {
  code=$?; trap - EXIT
  printf '%s\n' "$code" > outputs/token004-study/exit_code.txt
  tar -czf /var/tmp/voc-token004-results.tmp -C "$PWD" outputs/token004-study
  mv /var/tmp/voc-token004-results.tmp /var/tmp/voc-token004-results.tar.gz
  chmod 644 /var/tmp/voc-token004-results.tar.gz
  sha256sum /var/tmp/voc-token004-results.tar.gz > /var/tmp/voc-token004-check.tmp
  mv /var/tmp/voc-token004-check.tmp /var/tmp/voc-token004-results.sha256
  systemd-run --unit=voc-token004-archive-stop --on-active=360s /sbin/poweroff
  exit "$code"
}
trap finish EXIT
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader > outputs/token004-study/hardware.csv
for phase in "${phases[@]}"; do
  # A separate process releases vLLM and the encoder before loading the next bank.
  python -u -m "$runner" "$phase" > "outputs/token004-study/$phase.log" 2>&1
done
