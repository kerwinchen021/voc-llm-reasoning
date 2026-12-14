#!/bin/zsh
# VoC v70b (fast shared-prefix sampler) driver on the rented RTX 5090 (instance 63747713, CreativeMachines, user-approved).
# Stops the slow v70 run, uploads v70b, runs the greedy check vs v68 then the full job, polls every 5 min, copies shards to ../results_b/.
cd "$(dirname "$0")"; exec > >(tee -a v70b_driver.log) 2>&1
echo "=== $(date) v70b driver start"
K="$HOME/.ssh/panfeng_ra3_ed25519"
mk() { S=(ssh -i "$K" -o IdentitiesOnly=yes -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o LogLevel=ERROR -o ConnectTimeout=20 -o ServerAliveInterval=30 -p "$2" root@"$1"); }
OK=0
for i in {1..20}; do
  while read HOST PORT; do mk $HOST $PORT; "${S[@]}" true < /dev/null && { OK=1; echo "connected via $HOST:$PORT"; break; }; done < v70_conn2.txt
  [ $OK = 1 ] && break; echo "ssh not ready ($i)"; sleep 20
done
RUN=/workspace/voc/v70b; PKG=v70bpkg.tgz; PKGSHA=10145b67ecbfbe9308958fcf743d97ef34addd4473c45cbed631d12c1d3ad630
[ "$(shasum -a 256 $PKG | cut -d' ' -f1)" = "$PKGSHA" ] || { echo "package hash mismatch"; exit 2; }
"${S[@]}" "pkill -f verify_sample_job.py; pkill -f run_v70.sh; sleep 3; nvidia-smi --query-gpu=memory.used --format=csv,noheader" < /dev/null
if "${S[@]}" "[ -f $RUN/pid ] && kill -0 \$(cat $RUN/pid)" < /dev/null; then echo "v70b already running"; else
  "${S[@]}" "mkdir -p $RUN && cat > $RUN/pkg.tgz" < $PKG || exit 4
  "${S[@]}" "cd $RUN && rm -rf src && tar xzf pkg.tgz && cd src && sha256sum --check SHA256SUMS" < /dev/null || { echo "remote hash check failed"; exit 4; }
  "${S[@]}" "cd $RUN/src && VOC_PYTHON=/venv/main/bin/python setsid nohup ./run_v70b.sh $RUN/out < /dev/null > $RUN/full.log 2>&1 & echo \$! > $RUN/pid" < /dev/null > /dev/null 2>&1 &!
  sleep 30
fi
R=../results_b; mkdir -p $R/out/06b $R/out/check
while true; do
  ST=$("${S[@]}" "if [ -f $RUN/out/ALL_DONE ]; then echo complete; elif [ -f $RUN/pid ] && kill -0 \$(cat $RUN/pid) 2>/dev/null; then echo running; else echo failed; fi" < /dev/null)
  "${S[@]}" "cat $RUN/full.log" < /dev/null > $R/full.log 2>/dev/null
  echo "$(date '+%F %T') $ST $(grep -o '\"row\": [0-9]*[^}]*' $R/full.log | tail -1) $(cat $R/out/check/CHECK 2>/dev/null)"
  for f in $("${S[@]}" "cd $RUN/out && ls check/CHECK check/DONE 06b/shard_*.jsonl 06b/DONE 2>/dev/null" < /dev/null); do
    [ -f "$R/out/$f" ] || { "${S[@]}" "cat $RUN/out/$f" < /dev/null > "$R/out/$f.part" && mv "$R/out/$f.part" "$R/out/$f"; }
  done
  [ "$ST" = complete ] && { touch $R/ALL_DONE; echo "=== $(date) complete"; break; }
  [ "$ST" = failed ] && { echo "=== $(date) FAILED"; tail -40 $R/full.log; touch $R/FAILED; break; }
  sleep 120
done
