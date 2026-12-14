#!/bin/zsh
# Optional for panfeng_scheduler: print "<done> <total>" for the running job.
${=SSH} "python3 -c \"import json;m=json.load(open('/workspace/voc/signal-acquisition/out/manifest.json'));print(m['done'],m['target'])\" 2>/dev/null || echo 0 0"
