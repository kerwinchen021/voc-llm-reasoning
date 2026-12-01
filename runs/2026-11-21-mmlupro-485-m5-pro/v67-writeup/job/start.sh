#!/bin/zsh
# VoC v67: full write-ups after every 32 thinking tokens on finished v65 traces (0.6B 300 q, 1.7B 200 q, x2 traces).
set -u
ZIP=../panfeng-voc-v67-writeup.zip; ZIPSHA=1bb22ead21429c46009fdca2c42eaca28270e5fa39cb9cd3194ebdefbe0e5a6d; RUN=/workspace/voc/v67
[ "$(shasum -a 256 "$ZIP" | cut -d' ' -f1)" = "$ZIPSHA" ] || { echo "package hash mismatch"; exit 2; }
if ${=SSH} "[ -f $RUN/pid ] && kill -0 \$(cat $RUN/pid)" < /dev/null; then echo "adopting running run"; exit 0; fi
${=SSH} "test -f /workspace/voc/v65/out/ALL_DONE" < /dev/null || { echo "inputs missing (v65 not finished)"; exit 3; }
${=SSH} "mkdir -p $RUN && cat > $RUN/pkg.zip" < "$ZIP" || exit 4
${=SSH} "cd $RUN && rm -rf pkg && mkdir pkg && cd pkg && python3 -m zipfile -e ../pkg.zip . && chmod +x run_writeup.sh" < /dev/null || exit 4
${=SSH} "cd $RUN/pkg && setsid nohup ./run_writeup.sh $RUN/out < /dev/null > $RUN/full.log 2>&1 & echo \$! > $RUN/pid" < /dev/null > /dev/null 2>&1 &!
for i in {1..12}; do sleep 5; ${=SSH} "[ -f $RUN/pid ] && kill -0 \$(cat $RUN/pid)" < /dev/null && break; done
${=SSH} "[ -f $RUN/pid ] && kill -0 \$(cat $RUN/pid)" < /dev/null || { ${=SSH} "tail -20 $RUN/full.log" < /dev/null; echo "did not start"; exit 8; }
echo "started"
