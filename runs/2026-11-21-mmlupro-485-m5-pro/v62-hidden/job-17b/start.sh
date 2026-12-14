#!/bin/zsh
# VoC v62 per-step + hidden states, generator qwen3-1.7b: upload, smoke, start full run in background.
# Called by panfeng_scheduler with $SSH and CUDA_VISIBLE_DEVICES; cwd = this directory.
set -u
ZIP=../panfeng-voc-v62-collect.zip
ZIPSHA=1409213639c2034214f2be6c0bdb9d4dd541378fcafc2315b1a3daf6dd83e72c
RUN=/workspace/voc/v62-collect-17b
GEN=17b
[ "$(shasum -a 256 "$ZIP" | cut -d' ' -f1)" = "$ZIPSHA" ] || { echo "package hash mismatch"; exit 2; }
if ${=SSH} "[ -f $RUN/pid ] && kill -0 \$(cat $RUN/pid)" < /dev/null; then echo "adopting running full run (pid alive)"; exit 0; fi
${=SSH} "rm -rf $RUN/pkg $RUN/smoke; echo free MB: \$(df -BM --output=avail /workspace | tail -1); du -sh /workspace/voc/* 2>/dev/null" < /dev/null
MODELS=$(${=SSH} "GEN=$GEN bash -s" <<'FIND'
A6=f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b
S1=169ad53ec313c3a34b06c0809216e4fc072cce444a5d4ff2b59690d064130ed5
S2=912becff8d60672aa8628ef08c05898d9adf17c2ad4ae3caf99b065622fdeff9
avail() { df -BM --output=avail /workspace | tail -1 | tr -dc 0-9; }
M6=""
f0=/workspace/voc/qwen3-0.6b/model.safetensors
[ -f "$f0" ] && [ "$(sha256sum "$f0" | cut -c1-64)" = $A6 ] && M6=/workspace/voc/qwen3-0.6b
[ -n "$M6" ] || for f in $(find -L /workspace -maxdepth 8 -name model.safetensors 2>/dev/null | sort -u); do
  [ "$(sha256sum "$f" | cut -c1-64)" = $A6 ] && { M6=$(dirname "$f"); break; }
done
if [ -z "$M6" ] && [ "$(avail)" -gt 1900 ]; then
  /venv/main/bin/python -c "from huggingface_hub import snapshot_download as s; s('Qwen/Qwen3-0.6B', revision='c1899de289a04d12100db370d81485cdf75e47ca', local_dir='/workspace/voc/qwen3-0.6b')" >/dev/null 2>&1
  [ -f "$f0" ] && [ "$(sha256sum "$f0" | cut -c1-64)" = $A6 ] && M6=/workspace/voc/qwen3-0.6b
fi
G=$M6
if [ "$GEN" = 17b ]; then
  D=/workspace/voc/qwen3-1.7b
  ok() { [ -f $D/model-00001-of-00002.safetensors ] && [ "$(sha256sum $D/model-00001-of-00002.safetensors | cut -c1-64)" = $S1 ] && [ "$(sha256sum $D/model-00002-of-00002.safetensors | cut -c1-64)" = $S2 ]; }
  if ! ok; then
    if [ "$(avail)" -gt 4600 ]; then
      /venv/main/bin/python -c "from huggingface_hub import snapshot_download as s; s('Qwen/Qwen3-1.7B', revision='70d244cc86ccca08cf5af4e1e306ecf908b1ad5e', local_dir='$D')" >/dev/null 2>&1
    else echo "NOSPACE $(avail)"; fi
  fi
  ok && G=$D || G=""
fi
echo "$M6 $G"
FIND
)
echo "models: $MODELS"
case "$MODELS" in *NOSPACE*) echo "not enough disk for Qwen3-1.7B (need ~4.6GB free); not deleting other projects' files"; exit 6;; esac
M6=${MODELS%% *}; MODEL=${MODELS##* }
[ -n "$M6" ] && [ -n "$MODEL" ] && [ "$MODEL" != "$M6" -o "$GEN" = 06b ] || { echo "pinned weights not found"; exit 3; }
${=SSH} "mkdir -p $RUN && cat > $RUN/pkg.zip" < "$ZIP" || exit 4
${=SSH} "cd $RUN && rm -rf pkg && mkdir pkg && cd pkg && python3 -m zipfile -e ../pkg.zip . && chmod +x run_collect.sh" || exit 4
${=SSH} "/venv/main/bin/python -c 'import transformers, safetensors, scipy, sklearn' 2>/dev/null || /venv/main/bin/python -m pip install -q --no-cache-dir 'transformers==5.24.0' safetensors pyarrow scipy scikit-learn 2>&1 | tail -2"
${=SSH} "cd $RUN/pkg && PYTHONPATH=\$PWD:\$PWD/base HF_HUB_OFFLINE=1 /venv/main/bin/python -c 'import run_v62_collect' 2>&1 | tail -3" > import.log
grep -q "Error" import.log && { cat import.log; echo "import check failed"; exit 7; }
echo "smoke"
${=SSH} "cd $RUN/pkg && timeout 3600 ./run_collect.sh $MODEL $RUN/smoke --smoke --package-model $M6 > $RUN/smoke.log 2>&1" || { ${=SSH} "tail -30 $RUN/smoke.log"; echo "smoke failed"; exit 5; }
${=SSH} "cd $RUN/pkg && setsid nohup ./run_collect.sh $MODEL $RUN/out --package-model $M6 < /dev/null > $RUN/full.log 2>&1 & echo \$! > $RUN/pid" < /dev/null > /dev/null 2>&1 &!
for i in {1..12}; do
  sleep 5
  ${=SSH} "[ -f $RUN/pid ] && kill -0 \$(cat $RUN/pid)" < /dev/null && break
done
${=SSH} "[ -f $RUN/pid ] && kill -0 \$(cat $RUN/pid)" < /dev/null || { echo "full run did not start"; exit 8; }
echo "started full run"
