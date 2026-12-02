#!/bin/zsh
mkdir -p ../results && ${=SSH} "cd /workspace/voc/v68r && tar czf - out/regen out/06b/*.jsonl out/06b/DONE full.log 2>/dev/null" | tar xzf - -C ../results || exit 1
ls ../results/out
