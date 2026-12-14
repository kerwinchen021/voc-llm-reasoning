#!/bin/zsh
# VoC fresh-validation-v1 (v60 p64_c512): upload, smoke test one batch, start the full run in the background.
# Called by panfeng_scheduler with $SSH (ssh prefix) and CUDA_VISIBLE_DEVICES (0 on 62213873); cwd = this directory.
set -u
ZIP=../panfeng-fresh-validation-v1.zip
ZIPSHA=54f7f1039c09b3242bdd25fff62b49c9b9d795a18dc9f0ad50f7dc7f75393578
RUN=/workspace/voc/fv1-v60
[ "$(shasum -a 256 "$ZIP" | cut -d' ' -f1)" = "$ZIPSHA" ] || { echo "package hash mismatch"; exit 2; }
# 2026-11-25: if the previous full run of this package is still alive (scheduler lost track after an ssh hiccup), adopt it.
if ${=SSH} "[ -f $RUN/pid ] && kill -0 \$(cat $RUN/pid)" < /dev/null; then echo "adopting running full run (pid alive)"; exit 0; fi
# Clean previous fresh-validation-v1 (v60 p64_c512) leftovers only if they are not a resumable run of this same package (VoC's own files).
${=SSH} 'rm -rf /workspace/voc/fv1-v60/pkg /workspace/voc/fv1-v60/smoke;  # keep out/ so a restarted job resumes
 echo "free MB: $(df -BM --output=avail /workspace | tail -1)"; du -sh /workspace/voc/* 2>/dev/null' < /dev/null
FREE=$(${=SSH} 'df -BM --output=avail /workspace | tail -1 | tr -dc 0-9' < /dev/null)
[ "${FREE:-0}" -ge 600 ] || { echo "only ${FREE}MB free on /workspace after VoC cleanup; need 600MB"; exit 6; }
MODEL=$(${=SSH} 'bash -s' <<'FIND'
M=""
f0=/workspace/voc/qwen3-0.6b/model.safetensors
[ -f "$f0" ] && [ "$(sha256sum "$f0" | cut -c1-64)" = f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b ] && M=/workspace/voc/qwen3-0.6b
[ -n "$M" ] || for f in $(find -L /workspace -maxdepth 8 -name model.safetensors 2>/dev/null | sort -u); do
  [ "$(sha256sum "$f" | cut -c1-64)" = f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b ] && { M=$(dirname "$f"); break; }
done
A=$(df -BM --output=avail /workspace | tail -1 | tr -dc 0-9)
if [ -z "$M" ] && [ "$A" -gt 1900 ]; then
  /venv/main/bin/python -c "from huggingface_hub import snapshot_download as s; s('Qwen/Qwen3-0.6B', revision='c1899de289a04d12100db370d81485cdf75e47ca', local_dir='/workspace/voc/qwen3-0.6b')" >/dev/null 2>&1
  f=/workspace/voc/qwen3-0.6b/model.safetensors
  [ -f "$f" ] && [ "$(sha256sum "$f" | cut -c1-64)" = f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b ] && M=/workspace/voc/qwen3-0.6b
fi
echo "$M"
FIND
)
[ -n "$MODEL" ] || { echo "pinned Qwen3-0.6B weights not found"; ${=SSH} 'find -L /workspace -maxdepth 8 -name model.safetensors -exec ls -laL {} \; 2>/dev/null | head; df -h /workspace | tail -1'; exit 3; }
echo "model $MODEL"
${=SSH} "mkdir -p $RUN && cat > $RUN/pkg.zip" < "$ZIP" || exit 4
${=SSH} "cd $RUN && rm -rf pkg && mkdir pkg && cd pkg && python3 -m zipfile -e ../pkg.zip . && chmod +x run.sh run_batch.sh" || exit 4
echo "import check"
${=SSH} "cd $RUN/pkg && PYTHONPATH=\$PWD:\$PWD/base HF_HUB_OFFLINE=1 /venv/main/bin/python -c 'import run_v60_batch' 2>&1 | tail -3" > import.log
if grep -q "ModuleNotFoundError" import.log; then
  MISSING=$(grep -o "No module named '[^']*'" import.log | sed "s/No module named '//; s/'//" | cut -d. -f1 | sort -u | tr '\n' ' ')
  echo "installing missing: $MISSING"
  A=$(${=SSH} "df -BM --output=avail /workspace | tail -1 | tr -dc 0-9")
  [ "${A:-0}" -gt 300 ] || { echo "disk too small for pip: ${A}M"; exit 6; }
  for i in 1 2 3 4 5; do
    ${=SSH} "/venv/main/bin/python -m pip install -q --no-cache-dir $MISSING scikit-learn 2>&1 | tail -2"
    ${=SSH} "cd $RUN/pkg && PYTHONPATH=\$PWD:\$PWD/base HF_HUB_OFFLINE=1 /venv/main/bin/python -c 'import run_v60_batch' 2>&1 | tail -3" > import.log
    grep -q "ModuleNotFoundError" import.log || break
    MISSING=$(grep -o "No module named '[^']*'" import.log | sed "s/No module named '//; s/'//" | cut -d. -f1 | sort -u | tr '\n' ' ')
    echo "still missing: $MISSING"
  done
fi
grep -q "Error" import.log && { cat import.log; echo "import check failed"; exit 7; }
# 2026-11-23 13:10 dispatcher: new instance 62213873 image lacks transformers (loaded lazily, so the import
# check above cannot see it). Pin the version used on the old Panfeng image (transformers 5.24.0).
${=SSH} "/venv/main/bin/python -c 'import transformers, safetensors, scipy, sklearn' 2>/dev/null || /venv/main/bin/python -m pip install -q --no-cache-dir 'transformers==5.24.0' safetensors pyarrow scipy scikit-learn 2>&1 | tail -2"
${=SSH} "/venv/main/bin/python -c 'import transformers; print(\"transformers\", transformers.__version__)'" || { echo "transformers install failed"; exit 7; }
echo "smoke"
${=SSH} "cd $RUN/pkg && timeout 2400 ./run_batch.sh $MODEL $RUN/smoke --smoke > $RUN/smoke.log 2>&1" || { ${=SSH} "tail -30 $RUN/smoke.log"; echo "smoke failed"; exit 5; }
# Launch detached. On 2026-11-23 the foreground ssh did not return until the 41-min run ended (blocking the
# scheduler), so the launching ssh itself runs in the local background and we confirm the remote pid instead.
${=SSH} "cd $RUN/pkg && setsid nohup ./run_batch.sh $MODEL $RUN/out < /dev/null > $RUN/full.log 2>&1 & echo \$! > $RUN/pid" < /dev/null > /dev/null 2>&1 &!
for i in {1..12}; do
  sleep 5
  ${=SSH} "[ -f $RUN/pid ] && kill -0 \$(cat $RUN/pid)" < /dev/null && break
done
${=SSH} "[ -f $RUN/pid ] && kill -0 \$(cat $RUN/pid)" < /dev/null || { echo "full run did not start"; exit 8; }
echo "started full run"
