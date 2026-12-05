#!/bin/sh
# v70 sampled-VERIFY data (GPU).  Usage: ./run_v70.sh MODEL_DIR OUT_DIR      (RTX 5090: about 40 minutes for 4,400 rows)
#   1) greedy check: 20 rows decoded greedily must agree with v68's banked forced exits (v68_check.jsonl), else stop;
#   2) every v60 row of ../data/rows.jsonl: K=4 sampled short answers at every 8th answer token and every line end.
set -eu
cd "$(dirname "$0")"
M=$1; OUT=$2; PY=${VOC_PYTHON:-python3}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[ -f "$OUT/check/DONE" ] || $PY verify_sample_fast.py "$M" ../data/rows.jsonl "$OUT/check" --check 20 --check_file v68_check.jsonl --bpts 64
[ -f "$OUT/v70/DONE" ] || $PY verify_sample_fast.py "$M" ../data/rows.jsonl "$OUT/v70" --bpts "${BPTS:-24}"
echo "done: $OUT/v70"
