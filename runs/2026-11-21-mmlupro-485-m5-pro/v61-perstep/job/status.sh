#!/bin/zsh
# Print running | complete | failed for the VoC v61-perstep collect job.
R=/workspace/voc/v61-collect
${=SSH} "if grep -q '\"status\": *\"complete\"' $R/out/manifest.json 2>/dev/null; then echo complete;
elif [ -f $R/pid ] && kill -0 \$(cat $R/pid) 2>/dev/null; then echo running; else echo failed; fi"
