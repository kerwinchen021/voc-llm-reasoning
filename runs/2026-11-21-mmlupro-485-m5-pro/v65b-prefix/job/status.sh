#!/bin/zsh
R=/workspace/voc/v65b
${=SSH} "if [ -f $R/out/ALL_DONE ]; then echo complete; elif [ -f $R/pid ] && kill -0 \$(cat $R/pid) 2>/dev/null; then echo running; else echo failed; fi" < /dev/null
