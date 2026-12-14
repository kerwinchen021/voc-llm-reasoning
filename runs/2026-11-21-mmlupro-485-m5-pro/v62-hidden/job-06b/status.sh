#!/bin/zsh
# Print running | complete | failed for the VoC v62-hidden 06b collect job.
R=/workspace/voc/v62-collect-06b
${=SSH} "if grep -q '\"status\": *\"complete\"' $R/out/manifest.json 2>/dev/null; then echo complete;
elif [ -f $R/pid ] && kill -0 \$(cat $R/pid) 2>/dev/null; then echo running; else echo failed; fi"
