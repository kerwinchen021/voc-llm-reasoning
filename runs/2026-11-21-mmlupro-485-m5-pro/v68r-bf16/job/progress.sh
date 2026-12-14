#!/bin/zsh
# "<done> <total>" = rows of the bf16 v68 pass (after the regeneration check); also copies finished shards and the regen check.
${=SSH} "echo \$(grep -c '\"row\"' /workspace/voc/v68r/full.log 2>/dev/null) 4403" < /dev/null
mkdir -p ../results/partial
have=$(cd ../results/partial && ls shard_*.jsonl 2>/dev/null | tr '\n' ' ')
${=SSH} "cd /workspace/voc/v68r/out/06b 2>/dev/null && for f in shard_*.jsonl; do [ -f \"\$f\" ] || continue; case ' $have ' in *\" \$f \"*) ;; *) echo \$f \${f%.jsonl}.npy;; esac; done | head -8 | xargs -r tar czf - pca.pt" < /dev/null 2>/dev/null | tar xzf - -C ../results/partial 2>/dev/null
[ -f ../results/partial/regen_float16.jsonl ] || ${=SSH} "cd /workspace/voc/v68r/out/regen 2>/dev/null && [ -f REGEN_DONE ] && tar czf - regen_bfloat16.jsonl regen_float16.jsonl" < /dev/null 2>/dev/null | tar xzf - -C ../results/partial 2>/dev/null
true
