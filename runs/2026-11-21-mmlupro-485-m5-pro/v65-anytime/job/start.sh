#!/bin/zsh
# VoC v65 anytime reasoning: one thinking trace per (question, k), short answer + hidden state every 32 thinking tokens,
# full write-ups at thinking caps 128/256/512; 0.6B then 1.7B, 1,100 dev questions, K=6 traces (T=0.3 once, T=0.6 x5). cwd = this dir.
set -u
ZIP=../panfeng-voc-v65-anytime.zip; ZIPSHA=0aa241f4c635e6c33cab8a51f3db9b2147faaa5730a7dca423d46710052ee6f4; RUN=/workspace/voc/v65
[ "$(shasum -a 256 "$ZIP" | cut -d' ' -f1)" = "$ZIPSHA" ] || { echo "package hash mismatch"; exit 2; }
if ${=SSH} "[ -f $RUN/pid ] && kill -0 \$(cat $RUN/pid)" < /dev/null; then echo "adopting running run"; exit 0; fi
${=SSH} "test -f /workspace/voc/qwen3-0.6b/model.safetensors && test -f /workspace/voc/qwen3-1.7b/model-00002-of-00002.safetensors" < /dev/null || { echo "inputs missing"; exit 3; }
${=SSH} "mkdir -p $RUN && cat > $RUN/pkg.zip" < "$ZIP" || exit 4
${=SSH} "cd $RUN && rm -rf pkg && mkdir pkg && cd pkg && python3 -m zipfile -e ../pkg.zip . && chmod +x run_anytime.sh" < /dev/null || exit 4
${=SSH} "cd $RUN/pkg && setsid nohup ./run_anytime.sh $RUN/out < /dev/null > $RUN/full.log 2>&1 & echo \$! > $RUN/pid" < /dev/null > /dev/null 2>&1 &!
for i in {1..12}; do sleep 5; ${=SSH} "[ -f $RUN/pid ] && kill -0 \$(cat $RUN/pid)" < /dev/null && break; done
${=SSH} "[ -f $RUN/pid ] && kill -0 \$(cat $RUN/pid)" < /dev/null || { ${=SSH} "tail -20 $RUN/full.log" < /dev/null; echo "did not start"; exit 8; }
echo "started"
