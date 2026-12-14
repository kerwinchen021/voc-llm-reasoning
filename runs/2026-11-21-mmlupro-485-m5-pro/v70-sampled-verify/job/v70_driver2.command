#!/bin/zsh
# VoC v70 driver (user-approved 2026-12-02 14:13/15:00 ET: rent a new RTX 5090 on CreativeMachines, budget $10).
# Instance 63745988. Reads "HOST PORT" from v70_conn2.txt. Sets up, runs the job detached, then polls every 5 min and
# copies finished shards back to ../results/ until ALL_DONE. Log: v70_driver.log. Never stores credentials anywhere.
cd "$(dirname "$0")"; exec > >(tee -a v70_driver.log) 2>&1
echo "=== $(date) driver start"
K="$HOME/.ssh/panfeng_ra3_ed25519"
mk() { S=(ssh -i "$K" -o IdentitiesOnly=yes -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o LogLevel=ERROR -o ConnectTimeout=20 -o ServerAliveInterval=30 -p "$2" root@"$1"); }
OK=0
for i in {1..30}; do
  while read HOST PORT; do mk $HOST $PORT; "${S[@]}" true < /dev/null && { OK=1; echo "connected via $HOST:$PORT"; break; }; done < v70_conn2.txt
  [ $OK = 1 ] && break; echo "ssh not ready ($i)"; sleep 20
done
RUN=/workspace/voc/v70; PKG=v70pkg.tgz; PKGSHA=1f45eca3b2785892c7adcea52a2628663339cfe0328347a4588445af9ca9c64e
[ "$(shasum -a 256 $PKG | cut -d' ' -f1)" = "$PKGSHA" ] || { echo "package hash mismatch"; exit 2; }
"${S[@]}" "nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader; df -h /workspace | tail -1; ls /venv/main/bin/python" < /dev/null || { echo "ssh failed"; exit 3; }
if "${S[@]}" "[ -f $RUN/pid ] && kill -0 \$(cat $RUN/pid)" < /dev/null; then echo "job already running"; else
  "${S[@]}" "mkdir -p $RUN && cat > $RUN/pkg.tgz" < $PKG || exit 4
  "${S[@]}" "cd $RUN && rm -rf src && tar xzf pkg.tgz && cd src && sha256sum --check SHA256SUMS" < /dev/null || { echo "remote hash check failed"; exit 4; }
  "${S[@]}" 'bash -s' <<'SETUP'
set -x
PY=/venv/main/bin/python
$PY -c 'import transformers, safetensors' 2>/dev/null || $PY -m pip install -q --no-cache-dir 'transformers==5.24.0' safetensors 2>&1 | tail -2
$PY -c 'import transformers; print("transformers", transformers.__version__)'
f=/workspace/voc/qwen3-0.6b/model.safetensors
[ -f "$f" ] || $PY -c "from huggingface_hub import snapshot_download as s; s('Qwen/Qwen3-0.6B', revision='c1899de289a04d12100db370d81485cdf75e47ca', local_dir='/workspace/voc/qwen3-0.6b')" 2>&1 | tail -2
[ "$(sha256sum "$f" | cut -c1-64)" = f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b ] && echo MODEL_OK || echo MODEL_BAD
SETUP
  "${S[@]}" "test \$(sha256sum /workspace/voc/qwen3-0.6b/model.safetensors | cut -c1-64) = f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b" < /dev/null || { echo "model missing"; exit 5; }
  "${S[@]}" "cd $RUN/src && VOC_PYTHON=/venv/main/bin/python setsid nohup ./run_v70.sh $RUN/out < /dev/null > $RUN/full.log 2>&1 & echo \$! > $RUN/pid" < /dev/null > /dev/null 2>&1 &!
  sleep 30
fi
mkdir -p ../results/out/06b ../results/out/smoke
while true; do
  ST=$("${S[@]}" "if [ -f $RUN/out/ALL_DONE ]; then echo complete; elif [ -f $RUN/pid ] && kill -0 \$(cat $RUN/pid) 2>/dev/null; then echo running; else echo failed; fi" < /dev/null)
  "${S[@]}" "tail -c 300 $RUN/full.log; echo; ls $RUN/out/06b 2>/dev/null | wc -l; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader" < /dev/null > ../results/status.txt 2>&1
  echo "$(date '+%F %T') $ST $(tail -c 160 ../results/status.txt | tr '\n' ' ')"
  for f in $("${S[@]}" "cd $RUN/out && ls smoke/*.jsonl smoke/DONE 06b/shard_*.jsonl 06b/DONE 2>/dev/null" < /dev/null); do
    [ -f "../results/out/$f" ] || { "${S[@]}" "cat $RUN/out/$f" < /dev/null > "../results/out/$f.part" && mv "../results/out/$f.part" "../results/out/$f"; }
  done
  "${S[@]}" "cat $RUN/full.log" < /dev/null > ../results/full.log 2>/dev/null
  [ "$ST" = complete ] && { touch ../results/ALL_DONE; echo "=== $(date) complete"; break; }
  [ "$ST" = failed ] && { echo "=== $(date) FAILED"; "${S[@]}" "tail -40 $RUN/full.log" < /dev/null; touch ../results/FAILED; break; }
  sleep 300
done
