#!/bin/zsh
# "<done> <total>" = finished stages of 6; also mirror outputs read-only into ../results-partial every 30 min.
# 2026-11-28 17:40 ET: early stop of this (slow, memory-holding) v63b run so the GPU is freed for v63c and other projects.
# One-shot: when STOP_REQUESTED exists here, stop the run's process group and mark the output complete (all rows kept).
if [ -f STOP_REQUESTED ] && [ ! -f STOP_DONE ]; then
  ${=SSH} 'bash -s' > stop.log 2>&1 <<'STOP' && touch STOP_DONE
R=/workspace/voc/v63b
for p in $(pgrep -f run_sampling.sh) $(pgrep -f sample_job.py); do
  [ "$(readlink /proc/$p/cwd)" = "$R/pkg" ] && kill -TERM $p && echo "killed $p $(tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null)"
done
sleep 3
touch $R/out/ALL_DONE; echo "stopped early $(date -Is)" > $R/out/STOPPED_EARLY; echo ok
STOP
fi
P=../results-partial; S=$P/.stamp
if [ ! -f $S ] || [ $(( $(date +%s) - $(stat -f %m $S 2>/dev/null || echo 0) )) -gt 1800 ]; then
  mkdir -p $P && touch $S
  ${=SSH} "cd /workspace/voc/v63b && tar czf - out full.log smoke.log 2>/dev/null" < /dev/null | tar xzf - -C $P 2>/dev/null
fi
${=SSH} "echo \$(ls /workspace/voc/v63b/out/*/DONE 2>/dev/null | wc -l) 6" < /dev/null
