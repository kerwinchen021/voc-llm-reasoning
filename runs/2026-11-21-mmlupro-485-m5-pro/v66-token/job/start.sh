#!/bin/zsh
# VoC v66: per-token forced answers + free per-token states on 200 questions x 2 v65 traces (0.6B).
set -u
ZIP=../panfeng-voc-v66-token.zip; ZIPSHA=0bde51ab882a2a9781090214f69edde751dbe104414bcdd669c9302c5174ac78; RUN=/workspace/voc/v66
[ "$(shasum -a 256 "$ZIP" | cut -d' ' -f1)" = "$ZIPSHA" ] || { echo "package hash mismatch"; exit 2; }
if ${=SSH} "[ -f $RUN/pid ] && kill -0 \$(cat $RUN/pid)" < /dev/null; then echo "adopting running run"; exit 0; fi
${=SSH} "test -f /workspace/voc/v65/out/06b/batches/T0.3_00003.jsonl && test -f /workspace/voc/v65/out/06b/batches/T0.6_00003.jsonl" < /dev/null || { echo "inputs missing (v65 0.6B traces)"; exit 3; }
${=SSH} "mkdir -p $RUN && cat > $RUN/pkg.zip" < "$ZIP" || exit 4
${=SSH} "cd $RUN && rm -rf pkg && mkdir pkg && cd pkg && python3 -m zipfile -e ../pkg.zip . && chmod +x run_token.sh" < /dev/null || exit 4
${=SSH} "cd $RUN/pkg && setsid nohup ./run_token.sh $RUN/out < /dev/null > $RUN/full.log 2>&1 & echo \$! > $RUN/pid" < /dev/null > /dev/null 2>&1 &!
for i in {1..12}; do sleep 5; ${=SSH} "[ -f $RUN/pid ] && kill -0 \$(cat $RUN/pid)" < /dev/null && break; done
${=SSH} "[ -f $RUN/pid ] && kill -0 \$(cat $RUN/pid)" < /dev/null || { ${=SSH} "tail -20 $RUN/full.log" < /dev/null; echo "did not start"; exit 8; }
echo "started"
