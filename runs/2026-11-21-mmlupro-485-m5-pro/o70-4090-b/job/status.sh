#!/bin/zsh
# Print running | complete | failed for the VoC o70-seeds job.
R=/workspace/voc/o70-4090-b
${=SSH} "if grep -q '\"status\": *\"complete\"' $R/out/manifest.json 2>/dev/null; then echo complete;
elif [ -f $R/pid ] && kill -0 \$(cat $R/pid) 2>/dev/null; then echo running; else echo failed; fi"
