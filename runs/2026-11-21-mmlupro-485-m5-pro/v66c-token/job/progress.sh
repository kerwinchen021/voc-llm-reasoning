#!/bin/zsh
# "<done> <total>" = finished traces (smoke 4 + 1.7B 400 + 0.6B 600)
${=SSH} "echo \$(grep -c '\"trace\"' /workspace/voc/v66c/full.log 2>/dev/null) 1004" < /dev/null
