#!/bin/zsh
# "<done> <total>" = finished stages of 6; also mirror outputs read-only into ../results-partial every 30 min.
P=../results-partial; S=$P/.stamp
if [ ! -f $S ] || [ $(( $(date +%s) - $(stat -f %m $S 2>/dev/null || echo 0) )) -gt 1800 ]; then
  mkdir -p $P && touch $S
  ${=SSH} "cd /workspace/voc/v63b && tar czf - out full.log smoke.log 2>/dev/null" < /dev/null | tar xzf - -C $P 2>/dev/null
fi
${=SSH} "echo \$(ls /workspace/voc/v63b/out/*/DONE 2>/dev/null | wc -l) 6" < /dev/null
