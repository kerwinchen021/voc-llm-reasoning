#!/bin/bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
src="$root/.cache/v68-eval-src-585a68e"
py="$root/.cache/v68-eval-venv/bin/python"
hf="$root/.cache/huggingface/hub"
model="$hf/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca"
gold="$hf/datasets--HuggingFaceH4--MATH-500/snapshots/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be/test.jsonl"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
cd "$src"
score() {
    "$py" evaluation/zhuowei/score_runs.py --dataset-jsonl "$gold" --selected-ids "$1" --baseline no_early_exit --runs "$2/runs.jsonl" --out-dir "$2/report"
}
score "$here/dev/ids.txt" "$here/dev"
"$py" "$here/summarize.py" "$here/dev" --dev
"$py" inference/run_math500.py --model "$model" --device mps --dtype float16 --holdout \
    --questions "$here/holdout/questions.jsonl" --seeds 103303 103307 \
    --methods voc_balanced no_early_exit voc_accuracy_first voc_token_first fixed_cap_256 confidence_w16_p90 \
    --out "$here/holdout/runs.jsonl" >> "$here/holdout/run.log" 2>&1
score evaluation/zhuowei/holdout50/selected_ids.txt "$here/holdout"
"$py" "$here/summarize.py" "$here/holdout"
