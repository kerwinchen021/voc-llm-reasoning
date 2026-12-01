#!/bin/zsh
# "<done> <total>" = finished batches (0.6B: 104 at batch 64, 1.7B: 138 at batch 48)
${=SSH} "echo \$(ls /workspace/voc/v65/out/06b/batches/*.jsonl /workspace/voc/v65/out/17b/batches/*.jsonl 2>/dev/null | wc -l) 242" < /dev/null
