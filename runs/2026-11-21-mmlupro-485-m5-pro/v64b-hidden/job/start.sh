#!/bin/zsh
# VoC v64: prefill-only hidden states at the end of every finished v63 sample (answer-confidence probe). cwd = this dir.
set -u
ZIP=../panfeng-voc-v64b-hidden.zip; ZIPSHA=28b34dbf7ae74a1ea6605f35d41ed2d17e9322b10eb88933630812d3bfb64de9; RUN=/workspace/voc/v64b
[ "$(shasum -a 256 "$ZIP" | cut -d' ' -f1)" = "$ZIPSHA" ] || { echo "package hash mismatch"; exit 2; }
if ${=SSH} "[ -f $RUN/pid ] && kill -0 \$(cat $RUN/pid)" < /dev/null; then echo "adopting running run"; exit 0; fi
${=SSH} "test -f /workspace/voc/qwen3-0.6b/model.safetensors && test -f /workspace/voc/qwen3-1.7b/model-00002-of-00002.safetensors && test -f /workspace/voc/v63c/out/17b_L128/DONE" < /dev/null || { echo "inputs missing"; exit 3; }
${=SSH} "mkdir -p $RUN && cat > $RUN/pkg.zip" < "$ZIP" || exit 4
${=SSH} "cd $RUN && rm -rf pkg && mkdir pkg && cd pkg && python3 -m zipfile -e ../pkg.zip . && chmod +x run_hidden.sh" < /dev/null || exit 4
${=SSH} "cd $RUN/pkg && setsid nohup ./run_hidden.sh $RUN/out < /dev/null > $RUN/full.log 2>&1 & echo \$! > $RUN/pid" < /dev/null > /dev/null 2>&1 &!
for i in {1..12}; do sleep 5; ${=SSH} "[ -f $RUN/pid ] && kill -0 \$(cat $RUN/pid)" < /dev/null && break; done
${=SSH} "[ -f $RUN/pid ] && kill -0 \$(cat $RUN/pid)" < /dev/null || { ${=SSH} "tail -20 $RUN/full.log" < /dev/null; echo "did not start"; exit 8; }
echo "started"
