#!/bin/bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
src="$root/.cache/v68-eval-src-585a68e"
py="$root/.cache/v68-eval-venv/bin/python"
gold="$root/.cache/huggingface/hub/datasets--HuggingFaceH4--MATH-500/snapshots/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be/test.jsonl"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
cd "$here"
stage() { date "+%F %T %Z $*" | tee STAGE.txt; }
trap 'rc=$?; if [[ $rc -ne 0 ]]; then stage "Failed (exit $rc), see job.log and phase run.log"; fi' EXIT
test "$(git -C "$src" rev-parse HEAD)" = 1e352c568cc75c7ec4eb20f52ecdbc28ccf955db
git -C "$src" diff --quiet HEAD -- controller/v68/model/ controller/v68/scripts/voc_controller.py inference/run_math500.py evaluation/zhuowei/
stage 'Calibration on 24 development questions'
"$py" prepare.py dev
"$py" infer.py dev >>dev/run.log 2>&1
"$py" prepare.py test
stage 'Frozen random schedule, testing three policies on 100 fresh questions'
"$py" infer.py test >>test/run.log 2>&1
stage 'Scoring all three policies and checking paired outcomes'
"$py" "$src/evaluation/zhuowei/score_runs.py" --dataset-jsonl "$gold" --selected-ids test/ids.txt --runs test/runs.jsonl --baseline random_stop --out-dir test/report
"$py" analyze.py
stage 'Completed, see test/RESULTS.md'
