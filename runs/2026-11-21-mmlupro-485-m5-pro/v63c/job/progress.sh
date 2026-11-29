#!/bin/zsh
# "<done> <total>" = finished stages of 6; also mirror outputs read-only into ../results-partial every 30 min.
# 2026-11-28 21:20 ET one-shot code swap for this running job: the sampler kept per-step vocab scores (~15 GB at batch 96),
# forcing batch 24 and ~480 tok/s. Upload the fixed sample_job.py + SHA256SUMS into the running package, then stop only this
# job's python worker; run_sampling.sh restarts the stage after 5 min with the new code and resumes all written rows.
if [ -f SWAP_REQUESTED ] && [ ! -f SWAP_DONE ]; then
  ${=SSH} "cat > /workspace/voc/v63c/pkg/sample_job.py.new" < ../src/sample_job.py && \
  ${=SSH} "cat > /workspace/voc/v63c/pkg/SHA256SUMS.new" < ../src/SHA256SUMS && \
  ${=SSH} 'bash -s' > swap.log 2>&1 <<'SWAP' && touch SWAP_DONE
R=/workspace/voc/v63c/pkg
cd $R && mv -f sample_job.py.new sample_job.py && mv -f SHA256SUMS.new SHA256SUMS && sha256sum --quiet --check SHA256SUMS && echo "code swapped"
for p in $(pgrep -f sample_job.py); do
  [ "$(readlink /proc/$p/cwd)" = "$R" ] && kill -TERM $p && echo "stopped worker $p"
done
echo ok
SWAP
fi
P=../results-partial; S=$P/.stamp
if [ ! -f $S ] || [ $(( $(date +%s) - $(stat -f %m $S 2>/dev/null || echo 0) )) -gt 1800 ]; then
  mkdir -p $P && touch $S
  ${=SSH} "cd /workspace/voc/v63c && tar czf - out full.log smoke.log 2>/dev/null" < /dev/null | tar xzf - -C $P 2>/dev/null
  mkdir -p $P/v63b && ${=SSH} "cd /workspace/voc/v63b && tar czf - out/06b_L256 2>/dev/null" < /dev/null | tar xzf - -C $P/v63b 2>/dev/null
fi
${=SSH} "echo \$(ls /workspace/voc/v63c/out/*/DONE 2>/dev/null | wc -l) 5" < /dev/null
