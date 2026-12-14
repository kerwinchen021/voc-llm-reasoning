#!/bin/zsh
mkdir -p ../results && ${=SSH} "cd /workspace/voc/v69 && tar czf - out/06b_nofeed full_b.log 2>/dev/null" | tar xzf - -C ../results || exit 1
ls ../results/out
