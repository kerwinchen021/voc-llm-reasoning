#!/bin/zsh
# "<done> <total>" = finished traces (smoke 4 + 0.6B 600 + 1.7B 400), counted in steps of 8
${=SSH} "echo \$(grep -h '\"trace\"' /workspace/voc/v67/full.log 2>/dev/null | wc -l | awk '{print \$1*8}') 1004" < /dev/null
