#!/bin/zsh
mkdir -p ../results && ${=SSH} "cd /workspace/voc/v63b/out/06b_L256 && tar czf - forced_T*.jsonl 2>/dev/null; " | tar xzf - -C ../results || exit 1
${=SSH} "cat /workspace/voc/v63f/full.log" > ../results/full.log 2>/dev/null; ls ../results
