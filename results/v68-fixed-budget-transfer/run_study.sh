#!/bin/bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
project=$(cd "$here/../.." && pwd)
src="$project/.cache/v68-eval-src-585a68e"
py="$project/.cache/v68-eval-venv/bin/python"
hf="$project/.cache/huggingface/hub"
model="$hf/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca"
gold="$hf/datasets--HuggingFaceH4--MATH-500/snapshots/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be/test.jsonl"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
cd "$src"
test "$(git rev-parse HEAD)" = 1e352c568cc75c7ec4eb20f52ecdbc28ccf955db
git diff --quiet HEAD -- controller/v68/model/ controller/v68/scripts/voc_controller.py inference/run_math500.py evaluation/zhuowei/
record_stage() { date "+%F %T %Z $*" | tee "$here/STAGE.txt"; }
trap 'rc=$?; if [[ $rc -ne 0 ]]; then record_stage "FAILED (exit $rc); see job.log and stage run.log"; fi' EXIT
infer() {
    local phase=$1
    shift
    "$py" inference/run_math500.py --model "$model" --device mps --dtype float16 \
        --questions "$here/$phase/questions.jsonl" --out "$here/$phase/runs.jsonl" "$@" >> "$here/$phase/run.log" 2>&1
}
score() {
    "$py" evaluation/zhuowei/score_runs.py --dataset-jsonl "$gold" --selected-ids "$here/$1/ids.txt" \
        --runs "$here/$1/runs.jsonl" --baseline "$2" --out-dir "$here/$1/report"
}
"$py" - "$here" <<'PY'
import hashlib, json, sys
from pathlib import Path
root = Path(sys.argv[1])
splits = {
    'dev': '2621e8665f23cff9384fbcfe7d211a6a797093c4a14e87c5f0e1e071f92c774a',
    'test': '4eefd88e428fa2bc0d3ee9d5f4d6493a92398a6d53aa0929633161efdf770448',
}
for name, sha in splits.items():
    ids = (root/name/'ids.txt').read_bytes()
    assert hashlib.sha256(ids).hexdigest() == sha
    questions = [json.loads(line) for line in (root/name/'questions.jsonl').read_bytes().splitlines()]
    assert [q['problem_id'] for q in questions] == ids.decode().splitlines()
    assert all(not {'answer', 'solution', 'correct'} & q.keys() for q in questions)
PY
record_stage 'Development: testing frozen v68 and seven fixed caps on 24 questions'
infer dev --seeds 103303 103307 --methods voc_token_first fixed_cap_288 fixed_cap_320 fixed_cap_352 fixed_cap_384 fixed_cap_416 fixed_cap_448 fixed_cap_480
score dev voc_token_first
"$py" "$here/analyze.py" select
cap=$("$py" -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected_method"])' "$here/dev/selection.json")
case "$cap" in fixed_cap_288|fixed_cap_320|fixed_cap_352|fixed_cap_384|fixed_cap_416|fixed_cap_448|fixed_cap_480) ;; *) exit 3;; esac
record_stage "Test: v68 vs $cap on 100 fresh questions"
infer test --holdout --seeds 103303 --methods voc_token_first "$cap"
infer test --holdout --seeds 103307 --methods "$cap" voc_token_first
score test "$cap"
"$py" "$here/analyze.py" report
record_stage 'Completed: see test/RESULTS.md'
