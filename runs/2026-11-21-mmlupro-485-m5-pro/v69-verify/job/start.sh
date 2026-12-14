#!/bin/zsh
# VoC v69: Original70-style arithmetic VERIFY inside the v60 answer (4400 leaderboard development rows, 0.6B).
set -u
ZIP=../panfeng-voc-v69-verify.zip; ZIPSHA=6829a8f533f9ef55c2c8dfbdb9fe29609bd7f4269e4b5f0aecf5f0f04c2547c1; RUN=/workspace/voc/v69
[ "$(shasum -a 256 "$ZIP" | cut -d' ' -f1)" = "$ZIPSHA" ] || { echo "package hash mismatch"; exit 2; }
if ${=SSH} "[ -f $RUN/pid ] && kill -0 \$(cat $RUN/pid)" < /dev/null; then echo "adopting running run"; exit 0; fi
${=SSH} "test -f /workspace/voc/qwen3-0.6b/model.safetensors" < /dev/null || { echo "inputs missing (qwen3-0.6b)"; exit 3; }
${=SSH} "mkdir -p $RUN && cat > $RUN/pkg.zip" < "$ZIP" || exit 4
${=SSH} "cd $RUN && rm -rf pkg && mkdir pkg && cd pkg && python3 -m zipfile -e ../pkg.zip . && chmod +x run_verify.sh" < /dev/null || exit 4
${=SSH} "cd $RUN/pkg && setsid nohup ./run_verify.sh $RUN/out < /dev/null > $RUN/full.log 2>&1 & echo \$! > $RUN/pid" < /dev/null > /dev/null 2>&1 &!
for i in {1..12}; do sleep 5; ${=SSH} "[ -f $RUN/pid ] && kill -0 \$(cat $RUN/pid)" < /dev/null && break; done
${=SSH} "[ -f $RUN/pid ] && kill -0 \$(cat $RUN/pid)" < /dev/null || { ${=SSH} "tail -20 $RUN/full.log" < /dev/null; echo "did not start"; exit 8; }
echo "started"
