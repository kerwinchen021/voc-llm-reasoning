#!/bin/zsh
# "<done> <total>" = saved (stage, T) hidden files of 18
${=SSH} "echo \$(ls /workspace/voc/v64b/out/*/hidden_T*.npy 2>/dev/null | wc -l) 6" < /dev/null
