#!/bin/zsh
# Optional for panfeng_scheduler: print "<done> <total>" for the running job.
# 2026-11-27 20:55: also mirror finished batches read-only into ../results-06b-partial at most every 30 min (monitoring only).
P=../results-06b-partial; S=$P/.stamp
if [ ! -f $S ] || [ $(( $(date +%s) - $(stat -f %m $S 2>/dev/null || echo 0) )) -gt 1800 ]; then
  mkdir -p $P && touch $S
  ${=SSH} "cd /workspace/voc/v62-collect-06b && tar czf - out/batches out/hidden smoke.log 2>/dev/null" < /dev/null | tar xzf - -C $P 2>/dev/null
fi
${=SSH} "python3 -c \"import json;m=json.load(open('/workspace/voc/v62-collect-06b/out/manifest.json'));print(m['done'],m['target'])\" 2>/dev/null || echo 0 0" < /dev/null
