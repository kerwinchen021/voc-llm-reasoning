#!/bin/zsh
# VoC v66c: per-token forced answers + free per-token states: 1.7B 200 questions x 2 traces, then 0.6B questions 200..499 x 2 traces.
set -u
ZIP=../panfeng-voc-v66c-token.zip; ZIPSHA=f0d294d086aee249223f46d5ba674267a48a5f13ad28f57ab0963f7814b68f4a; RUN=/workspace/voc/v66c
[ "$(shasum -a 256 "$ZIP" | cut -d' ' -f1)" = "$ZIPSHA" ] || { echo "package hash mismatch"; exit 2; }
if ${=SSH} "[ -f $RUN/pid ] && kill -0 \$(cat $RUN/pid)" < /dev/null; then echo "adopting running run"; exit 0; fi
${=SSH} "test -f /workspace/voc/v65/out/ALL_DONE" < /dev/null || { echo "inputs missing (v65 not finished)"; exit 3; }
${=SSH} "mkdir -p $RUN && cat > $RUN/pkg.zip" < "$ZIP" || exit 4
${=SSH} "cd $RUN && rm -rf pkg && mkdir pkg && cd pkg && python3 -m zipfile -e ../pkg.zip . && chmod +x run_token.sh" < /dev/null || exit 4
${=SSH} "cd $RUN/pkg && setsid nohup ./run_token.sh $RUN/out < /dev/null > $RUN/full.log 2>&1 & echo \$! > $RUN/pid" < /dev/null > /dev/null 2>&1 &!
for i in {1..12}; do sleep 5; ${=SSH} "[ -f $RUN/pid ] && kill -0 \$(cat $RUN/pid)" < /dev/null && break; done
${=SSH} "[ -f $RUN/pid ] && kill -0 \$(cat $RUN/pid)" < /dev/null || { ${=SSH} "tail -20 $RUN/full.log" < /dev/null; echo "did not start"; exit 8; }
echo "started"
