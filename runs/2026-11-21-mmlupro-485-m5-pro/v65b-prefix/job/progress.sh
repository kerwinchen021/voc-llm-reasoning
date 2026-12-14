#!/bin/zsh
# "<done> <total>" = processed v65 batches (104 + 138)
${=SSH} "echo \$(ls /workspace/voc/v65b/out/06b/*_pre.jsonl /workspace/voc/v65b/out/17b/*_pre.jsonl 2>/dev/null | wc -l) 242" < /dev/null
