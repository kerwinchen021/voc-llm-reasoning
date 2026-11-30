#!/bin/zsh
mkdir -p ../results && ${=SSH} "cd /workspace/voc/v64b && tar czf - out full.log 2>/dev/null" | tar xzf - -C ../results || exit 1
ls ../results/out
