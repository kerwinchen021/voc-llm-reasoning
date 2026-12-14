#!/bin/zsh
# VoC v69b control: same VERIFY positions as v69, plain greedy continuation WITHOUT checker feedback (same package dir; only the control runs).
set -u
ZIP=../panfeng-voc-v69b-control.zip; ZIPSHA=bbf85d19c825a67fee8052986856e3f435520530d18b07af1cd21b8f2343acd0; RUN=/workspace/voc/v69
[ "$(shasum -a 256 "$ZIP" | cut -d' ' -f1)" = "$ZIPSHA" ] || { echo "package hash mismatch"; exit 2; }
if ${=SSH} "[ -f $RUN/pid ] && kill -0 \$(cat $RUN/pid)" < /dev/null; then echo "adopting running run"; exit 0; fi
${=SSH} "test -f $RUN/out/06b/DONE" < /dev/null || { echo "inputs missing (v69 not finished)"; exit 3; }
${=SSH} "cat > $RUN/pkgb.zip" < "$ZIP" || exit 4
${=SSH} "cd $RUN && rm -f out/ALL_DONE && rm -rf pkg && mkdir pkg && cd pkg && python3 -m zipfile -e ../pkgb.zip . && chmod +x run_verify.sh" < /dev/null || exit 4
${=SSH} "cd $RUN/pkg && setsid nohup ./run_verify.sh $RUN/out < /dev/null > $RUN/full_b.log 2>&1 & echo \$! > $RUN/pid" < /dev/null > /dev/null 2>&1 &!
for i in {1..12}; do sleep 5; ${=SSH} "[ -f $RUN/pid ] && kill -0 \$(cat $RUN/pid)" < /dev/null && break; done
${=SSH} "[ -f $RUN/pid ] && kill -0 \$(cat $RUN/pid)" < /dev/null || { ${=SSH} "tail -20 $RUN/full_b.log" < /dev/null; echo "did not start"; exit 8; }
echo "started"
