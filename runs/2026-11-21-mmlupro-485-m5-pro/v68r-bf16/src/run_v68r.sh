#!/bin/sh
# v68r: precision check (bf16 vs fp16 greedy regeneration of v60 answers), then v68 per-token exit data in bfloat16.
set -u
cd "$(dirname "$0")"
sha256sum --quiet --check SHA256SUMS || exit 1
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${VOC_PYTHON:-/venv/main/bin/python}; OUT=$1; M=/workspace/voc/qwen3-0.6b
[ -f "$OUT/smoke_regen/REGEN_DONE" ] || $PY regen.py $M rows.jsonl "$OUT/smoke_regen" --smoke --bs 8 || { echo "smoke failed"; exit 5; }
[ -f "$OUT/smoke/DONE" ] || $PY answer_job.py $M rows.jsonl "$OUT/smoke" --smoke --sub 32 --dtype bfloat16 || { echo "smoke failed"; exit 5; }
[ -f "$OUT/regen/REGEN_DONE" ] || $PY regen.py $M rows.jsonl "$OUT/regen" --bs 32 || exit 6
[ -f "$OUT/06b/DONE" ] || $PY answer_job.py $M rows.jsonl "$OUT/06b" --sub 128 --dtype bfloat16 || exit 7
touch "$OUT/ALL_DONE"
