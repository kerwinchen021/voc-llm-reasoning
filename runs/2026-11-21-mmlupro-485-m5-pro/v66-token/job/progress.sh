#!/bin/zsh
# "<done> <total>" = finished traces of 400 (after the smoke run)
${=SSH} "echo \$(grep -c '\"trace\"' /workspace/voc/v66/full.log 2>/dev/null) 404" < /dev/null
