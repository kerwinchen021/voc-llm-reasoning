#!/bin/zsh
# "<done> <total>" = finished rows of 4400 (after the 3-row smoke run).
# Also copies finished shards (and the PCA basis) that are not here yet into ../results/partial, so analysis can start early.
${=SSH} "echo \$(grep -c '\"row\"' /workspace/voc/v68/full.log 2>/dev/null) 4403" < /dev/null
mkdir -p ../results/partial
have=$(cd ../results/partial && ls shard_*.jsonl 2>/dev/null | tr '\n' ' ')
${=SSH} "cd /workspace/voc/v68/out/06b 2>/dev/null && for f in shard_*.jsonl; do [ -f \"\$f\" ] || continue; case ' $have ' in *\" \$f \"*) ;; *) echo \$f \${f%.jsonl}.npy;; esac; done | head -8 | xargs -r tar czf - pca.pt" < /dev/null 2>/dev/null | tar xzf - -C ../results/partial 2>/dev/null
true
