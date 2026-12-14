#!/bin/zsh
# VoC v63 finalize: forced short answers for the 0.6B/L256 rows written by the old sampler (fair temperature comparison).
set -u
ZIP=../panfeng-voc-v63-finalize.zip; ZIPSHA=540fb45208e1c130d85e1df61e161b37a38c54644f4e5e4f3156cfb512468d6b; RUN=/workspace/voc/v63f
[ "$(shasum -a 256 "$ZIP" | cut -d' ' -f1)" = "$ZIPSHA" ] || { echo "package hash mismatch"; exit 2; }
if ${=SSH} "[ -f $RUN/pid ] && kill -0 \$(cat $RUN/pid)" < /dev/null; then echo "adopting"; exit 0; fi
${=SSH} "mkdir -p $RUN && cat > $RUN/pkg.zip" < "$ZIP" || exit 4
${=SSH} "cd $RUN && rm -rf pkg && mkdir pkg && cd pkg && python3 -m zipfile -e ../pkg.zip . && sha256sum --quiet --check SHA256SUMS" < /dev/null || exit 4
${=SSH} "cd $RUN/pkg && (HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True setsid nohup /venv/main/bin/python finalize.py /workspace/voc/qwen3-0.6b /workspace/voc/v63b/out/06b_L256 > $RUN/full.log 2>&1 && touch $RUN/DONE) < /dev/null > /dev/null 2>&1 & echo \$! > $RUN/pid" < /dev/null > /dev/null 2>&1 &!
sleep 15
${=SSH} "[ -f $RUN/pid ] && kill -0 \$(cat $RUN/pid)" < /dev/null && echo started || { ${=SSH} "tail -20 $RUN/full.log" < /dev/null; exit 8; }
