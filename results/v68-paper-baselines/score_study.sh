#!/bin/bash
set -euo pipefail
study_dir=$(cd "$(dirname "$0")" && pwd)
project_dir=$(cd "$study_dir/../.." && pwd)
cd "$project_dir"
py=".cache/v68-eval-venv/bin/python"
gold=".cache/huggingface/hub/datasets--HuggingFaceH4--MATH-500/snapshots/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be/test.jsonl"
"$py" evaluation/zhuowei/paper_baselines/audit_pairs.py
"$py" evaluation/zhuowei/score_runs.py --dataset-jsonl "$gold" --selected-ids "$study_dir/ids.txt" --runs "$study_dir/runs.jsonl" --baseline voc_token_first --out-dir "$study_dir/report"
"$py" evaluation/zhuowei/paper_baselines/update_leaderboard.py
