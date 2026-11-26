#!/bin/zsh
# Print running | complete | failed for the VoC fresh-validation-v1 (v60 p64_c512) job.
R=/workspace/voc/fv1-v60
${=SSH} "if grep -q '\"status\": *\"complete\"' $R/out/manifest.json 2>/dev/null; then echo complete;
elif [ -f $R/pid ] && kill -0 \$(cat $R/pid) 2>/dev/null; then echo running; else echo failed; fi"
