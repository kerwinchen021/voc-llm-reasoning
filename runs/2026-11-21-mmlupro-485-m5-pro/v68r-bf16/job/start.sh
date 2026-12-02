#!/bin/zsh
# VoC v68r: v68 data again in bfloat16 (v60's own dtype) + bf16/fp16 regeneration check. 4400 leaderboard rows, 0.6B.
set -u
ZIP=../panfeng-voc-v68r-bf16.zip; ZIPSHA=941cf44077f986301bbb89332e531336ad2aeb21483eaeb227e333798a60a426; RUN=/workspace/voc/v68r
[ "$(shasum -a 256 "$ZIP" | cut -d' ' -f1)" = "$ZIPSHA" ] || { echo "package hash mismatch"; exit 2; }
if ${=SSH} "[ -f $RUN/pid ] && kill -0 \$(cat $RUN/pid)" < /dev/null; then echo "adopting running run"; exit 0; fi
${=SSH} "test -f /workspace/voc/qwen3-0.6b/model.safetensors" < /dev/null || { echo "inputs missing (qwen3-0.6b)"; exit 3; }
${=SSH} "mkdir -p $RUN && cat > $RUN/pkg.zip" < "$ZIP" || exit 4
${=SSH} "cd $RUN && rm -rf pkg && mkdir pkg && cd pkg && python3 -m zipfile -e ../pkg.zip . && chmod +x run_v68r.sh" < /dev/null || exit 4
${=SSH} "cd $RUN/pkg && setsid nohup ./run_v68r.sh $RUN/out < /dev/null > $RUN/full.log 2>&1 & echo \$! > $RUN/pid" < /dev/null > /dev/null 2>&1 &!
for i in {1..12}; do sleep 5; ${=SSH} "[ -f $RUN/pid ] && kill -0 \$(cat $RUN/pid)" < /dev/null && break; done
${=SSH} "[ -f $RUN/pid ] && kill -0 \$(cat $RUN/pid)" < /dev/null || { ${=SSH} "tail -20 $RUN/full.log" < /dev/null; echo "did not start"; exit 8; }
echo "started"
