#!/bin/zsh
# VoC v63 stochastic-reasoning grid (resubmission, OOM-adaptive). Upload, smoke, start in background. cwd = this dir.
set -u
# RETIRED 2026-11-28 19:40 ET: superseded by v63c (voc-20261128152927), which resumes the same output dir. Never restart.
echo "v63b retired: superseded by v63c"; exit 9
ZIP=../panfeng-voc-v63-sampling.zip; ZIPSHA=d3fabe9ec0a356980b877d063ebe9aae635aec6ec3247f057022af13a8d8dea7; RUN=/workspace/voc/v63b
[ "$(shasum -a 256 "$ZIP" | cut -d' ' -f1)" = "$ZIPSHA" ] || { echo "package hash mismatch"; exit 2; }
if ${=SSH} "[ -f $RUN/pid ] && kill -0 \$(cat $RUN/pid)" < /dev/null; then echo "adopting running run"; exit 0; fi
M6=/workspace/voc/qwen3-0.6b; M17=/workspace/voc/qwen3-1.7b
${=SSH} "test -f $M6/model.safetensors && test -f $M17/model-00002-of-00002.safetensors" < /dev/null || { echo "model dirs missing"; exit 3; }
${=SSH} "mkdir -p $RUN && cat > $RUN/pkg.zip" < "$ZIP" || exit 4
${=SSH} "cd $RUN && rm -rf pkg smoke && mkdir pkg && cd pkg && python3 -m zipfile -e ../pkg.zip . && chmod +x run_sampling.sh" < /dev/null || exit 4
${=SSH} "cd $RUN/pkg && HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True timeout 900 /venv/main/bin/python sample_job.py $M6 $RUN/smoke --smoke > $RUN/smoke.log 2>&1 && test -f $RUN/smoke/DONE" < /dev/null || { ${=SSH} "tail -20 $RUN/smoke.log" < /dev/null; echo "smoke failed"; exit 5; }
${=SSH} "cd $RUN/pkg && setsid nohup ./run_sampling.sh $RUN/out $M6 $M17 < /dev/null > $RUN/full.log 2>&1 & echo \$! > $RUN/pid" < /dev/null > /dev/null 2>&1 &!
for i in {1..12}; do sleep 5; ${=SSH} "[ -f $RUN/pid ] && kill -0 \$(cat $RUN/pid)" < /dev/null && break; done
${=SSH} "[ -f $RUN/pid ] && kill -0 \$(cat $RUN/pid)" < /dev/null || { echo "did not start"; exit 8; }
echo "started"
