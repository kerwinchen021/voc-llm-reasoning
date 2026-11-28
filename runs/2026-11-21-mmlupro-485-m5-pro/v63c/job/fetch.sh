#!/bin/zsh
mkdir -p ../results && ${=SSH} "cd /workspace/voc/v63c && tar czf - out smoke.log full.log 2>/dev/null" | tar xzf - -C ../results || exit 1
ls ../results/out
