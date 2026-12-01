#!/bin/zsh
mkdir -p ../results && ${=SSH} "cd /workspace/voc/v66c && tar czf - out full.log 2>/dev/null" | tar xzf - -C ../results || exit 1
ls ../results/out
