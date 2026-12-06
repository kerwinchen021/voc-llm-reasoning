# Reproduce the MATH-500 evaluation environment

The 17-method leaderboard uses Qwen3-0.6B on Apple MPS in FP16. The original machine had an eight-core Apple M5 GPU. Run the commands below from the repository root on an Apple Silicon Mac with Python 3.11 and Git. Download the pinned inputs once. Inference and scoring can then run offline.

## Restore the archived run files

From the repository root, extract the measured JSONL files and development arrays into their original study directories. The scored CSVs, Python implementations and configuration files are directly available in the repository.

```sh
tar -xJf evaluation/zhuowei/replay-inputs.tar.xz
```

Archive SHA-256: `7516a65e361c85f24cae133e5129b5ec4ed2f756237a88355dcce2c8babe5f72`.

## Install and cache inputs

```sh
python3.11 -m venv .cache/v68-eval-venv
PY=.cache/v68-eval-venv/bin/python
"$PY" -m pip install -r evaluation/zhuowei/paper_baselines/requirements-eval.txt
"$PY" evaluation/zhuowei/paper_baselines/prepare_runtime.py

HUB="$PWD/.cache/huggingface/hub"
HF=.cache/v68-eval-venv/bin/hf
"$HF" download Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca --cache-dir "$HUB" \
  config.json generation_config.json merges.txt model.safetensors tokenizer.json tokenizer_config.json vocab.json
"$HF" download HuggingFaceH4/MATH-500 test.jsonl --repo-type dataset \
  --revision 6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be --cache-dir "$HUB"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
```

The setup reconstructs the original runtime from 37 files in team integration commit `585a68e3b387f8cc9bd31d000ede63f7e97a235f` and the archived confidence-baseline patch. It verifies the resulting local Git commit `1e352c568cc75c7ec4eb20f52ecdbc28ccf955db`, which appears in the per-attempt policy metadata. Git may fetch the integration commit from the project's private origin if the checkout does not contain it. The controller weights and PCA transform come from that team commit.

## Re-score all 17 methods

This verifies the published decisions against gold answers using Math-Verify. The scoring step can run on CPU.

```sh
PY=.cache/v68-eval-venv/bin/python
STUDY=results/v68-remaining-baselines
GOLD=.cache/huggingface/hub/datasets--HuggingFaceH4--MATH-500/snapshots/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be/test.jsonl
"$PY" evaluation/zhuowei/score_runs.py --dataset-jsonl "$GOLD" --selected-ids "$STUDY/ids.txt" \
  --runs "$STUDY/runs.jsonl" --baseline voc_token_first --out-dir .cache/math500-rescored
```

The expected coverage is 1,700 scored rows across 50 questions, two seeds and 17 methods. Compare `.cache/math500-rescored/per_attempt.csv` with the committed [per-attempt scores](../../../results/v68-remaining-baselines/report/per_attempt.csv).

## Measure v68 again

A fresh output path starts an independent inference run on the 50 leaderboard questions. The runner resumes completed question and seed pairs on subsequent invocations. Elapsed times vary with hardware and load.

```sh
PY=.cache/v68-eval-venv/bin/python
MODEL=.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca
"$PY" .cache/v68-eval-src-585a68e/inference/run_math500.py --model "$MODEL" --device mps \
  --dtype float16 --holdout --methods voc_token_first --seeds 103303 103307 \
  --questions results/v68-math500-20261203/holdout/questions.jsonl --out .cache/math500-replay/v68.jsonl
```

## Measure all 17 methods again

Use a disposable checkout for this full replay. The original batch entry points use fixed study paths, resume completed inference rows and regenerate intermediate reports. In that checkout, after setting up the environment, move the six existing inference outputs aside **once** to start fresh. The frozen study inputs, development-fitted heads and test IDs stay in place.

```sh
for path in \
  results/v68-math500-20261203/holdout/runs.jsonl \
  results/v68-paper-baselines/native_runs.jsonl \
  results/v68-historical-baselines/measured.jsonl \
  results/v68-remaining-baselines/online.jsonl \
  results/v68-remaining-baselines/thinkbrake.jsonl \
  results/v68-remaining-baselines/stream.jsonl
do
  if [ -f "$path" ] && [ ! -e "$path.published" ]; then
    mv "$path" "$path.published"
  fi
done
```

Then run these commands in sequence. If interrupted, resume at the interrupted command. The nine-method stage includes the four earlier configurations. The last stage adds the remaining eight.

```sh
set -e
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
PY=.cache/v68-eval-venv/bin/python
CODE=evaluation/zhuowei/paper_baselines
HOLDOUT=results/v68-math500-20261203/holdout
MODEL=.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca
"$PY" .cache/v68-eval-src-585a68e/inference/run_math500.py --model "$MODEL" --device mps \
  --dtype float16 --holdout --methods voc_token_first no_early_exit --seeds 103303 103307 \
  --questions "$HOLDOUT/questions.jsonl" --out "$HOLDOUT/runs.jsonl"
"$PY" "$CODE/run_paired.py"
"$PY" "$CODE/audit_pairs.py"
"$PY" "$CODE/run_historical.py"
"$PY" "$CODE/publish_historical.py" --grade
"$PY" "$CODE/run_remaining.py" online
"$PY" "$CODE/run_remaining.py" thinkbrake
"$PY" "$CODE/run_remaining.py" stream
"$PY" "$CODE/run_remaining.py" combine
"$PY" "$CODE/publish_remaining.py" --grade
```

Inspect the regenerated `results/v68-remaining-baselines/RESULTS.md` and `report/per_attempt.csv`. The frozen settings for CoDE-Stop, ThinkBrake and BELT are in [methods.json](../../../results/v68-remaining-baselines/methods.json). The archived method descriptions also cover DEER and the other configurations in the [17-method report](../../../results/v68-remaining-baselines/RESULTS.md).
