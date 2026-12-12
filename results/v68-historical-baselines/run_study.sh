#!/bin/bash
set -euo pipefail
study_dir=$(cd "$(dirname "$0")" && pwd)
project_dir=$(cd "$study_dir/../.." && pwd)
cd "$project_dir"
eval_py=.cache/v68-eval-venv/bin/python
base=evaluation/zhuowei/paper_baselines
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
stage() { date "+%F %T %Z $*" > "$study_dir/STAGE.txt"; cat "$study_dir/STAGE.txt"; }
trap 'rc=$?; if [[ $rc -ne 0 ]]; then stage "Failed (exit $rc). Inspect job.log"; fi' EXIT
stage "Development smoke test"
"$eval_py" "$base/run_historical.py" --smoke
stage "Complete holdout inference, 50 questions, two paired seeds"
"$eval_py" "$base/run_historical.py"
stage "Grade and publish verified results"
"$eval_py" "$base/publish_historical.py" --grade
if [[ $# -eq 1 ]]; then
    "$eval_py" "$1"
fi
stage "Completed"
