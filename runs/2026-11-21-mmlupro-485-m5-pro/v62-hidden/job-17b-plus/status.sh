#!/bin/zsh
# running while either job is alive; complete when v62 manifest complete and (v63 ALL_DONE or v63 never started); else failed.
R=/workspace/voc/v62-collect-17b; R2=/workspace/voc/v63-sampling
${=SSH} "a=0; [ -f $R/pid ] && kill -0 \$(cat $R/pid) 2>/dev/null && a=1; [ -f $R2/pid ] && kill -0 \$(cat $R2/pid) 2>/dev/null && a=1;
if [ \$a = 1 ]; then echo running;
elif grep -q '\"status\": *\"complete\"' $R/out/manifest.json 2>/dev/null && { [ -f $R2/out/ALL_DONE ] || [ ! -f $R2/pid ]; }; then echo complete;
else echo failed; fi"
