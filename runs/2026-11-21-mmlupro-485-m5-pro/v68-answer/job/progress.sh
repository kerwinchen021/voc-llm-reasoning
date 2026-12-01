#!/bin/zsh
# "<done> <total>" = finished rows of 4400 (after the 3-row smoke run)
${=SSH} "echo \$(grep -c '\"row\"' /workspace/voc/v68/full.log 2>/dev/null) 4403" < /dev/null
