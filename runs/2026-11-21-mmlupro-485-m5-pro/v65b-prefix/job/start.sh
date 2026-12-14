#!/bin/zsh
# VoC v65b: free per-step states (residual vectors before any answer, every 16 thinking tokens, + token log-prob/entropy)
# on the finished v65 traces; prefill only. Must run after v65 on the same instance. cwd = this dir.
set -u
ZIP=../panfeng-voc-v65b-prefix.zip; ZIPSHA=ddc6f37ec82b1dfa8d93eaa8a7c24c403294ce540c0d644554a86ccf8b8969a3; RUN=/workspace/voc/v65b
[ "$(shasum -a 256 "$ZIP" | cut -d' ' -f1)" = "$ZIPSHA" ] || { echo "package hash mismatch"; exit 2; }
if ${=SSH} "[ -f $RUN/pid ] && kill -0 \$(cat $RUN/pid)" < /dev/null; then echo "adopting running run"; exit 0; fi
${=SSH} "test -f /workspace/voc/v65/out/ALL_DONE" < /dev/null || { echo "inputs missing (v65 not finished)"; exit 3; }
${=SSH} "mkdir -p $RUN && cat > $RUN/pkg.zip" < "$ZIP" || exit 4
${=SSH} "cd $RUN && rm -rf pkg && mkdir pkg && cd pkg && python3 -m zipfile -e ../pkg.zip . && chmod +x run_prefix.sh" < /dev/null || exit 4
${=SSH} "cd $RUN/pkg && setsid nohup ./run_prefix.sh $RUN/out < /dev/null > $RUN/full.log 2>&1 & echo \$! > $RUN/pid" < /dev/null > /dev/null 2>&1 &!
for i in {1..12}; do sleep 5; ${=SSH} "[ -f $RUN/pid ] && kill -0 \$(cat $RUN/pid)" < /dev/null && break; done
${=SSH} "[ -f $RUN/pid ] && kill -0 \$(cat $RUN/pid)" < /dev/null || { ${=SSH} "tail -20 $RUN/full.log" < /dev/null; echo "did not start"; exit 8; }
echo "started"
