#!/bin/zsh
# "<done> <total>" = saved (stage, T) hidden files of 18
${=SSH} "echo \$(ls /workspace/voc/v64/out/*/hidden_T*.npy 2>/dev/null | wc -l) 18" < /dev/null
