# Fixed-budget chain-of-thought baseline

This guide covers the original [fixed-budget harness](../voc_baseline/). To run the final v68 system, use the [demo tutorial](DEMO.md). To reproduce the reported MATH-500 comparisons, follow the [evaluation guide](../evaluation/zhuowei/paper_baselines/REPRODUCE.md).

## What the harness measures

The harness measures how accuracy, token use and latency change as the reasoning budget increases. Its two-stage generation procedure uses a frozen dense Qwen3 model and the matching tokenizer. The example configurations use Qwen3-0.6B.

1. Generate at most **B** reasoning tokens. The model can finish early by emitting `</think>`. If it reaches the cap, the harness inserts the closing marker. A premature end-of-sequence token counts as an invalid answer.
2. Continue from the exact token prefix and allow at most **A** tokens for the final answer. Only the final answer goes to the grader. The model never sees the gold answer.
3. Use the same questions, prompt, sampling settings and configured seeds across budgets. The reasoning seed is shared across budgets for a given problem and seed. The final-answer seed also depends on the budget.

The real-model examples use **B = 512, 1,024 or 2,048** and **A = 128**. These are development settings for this harness. The [final v68 comparisons](../results/README.md) define their own budgets and controls.

Generated tokens include both stages. The second call processes the prefix again. The harness records that extra input, including inserted markers, in the submitted token count and measures elapsed time separately. This baseline runs without a controller, tool calls, VERIFY or RESTART. See the [comparison policies](../baselines/README.md) for other approaches.

## Check the harness offline

Run these commands from the repository root. The fixture requires only Python 3.10 or later. Use a fresh output directory for each run to preserve existing logs.

```bash
python3.11 -m unittest discover -s tests -p 'test_baseline.py' -v
python3.11 -m voc_baseline --config configs/fixture.json --output outputs/fixture-001
```

The [fixture](../configs/fixture.json) runs three scripted questions at three budgets. Expect nine records in total. Each budget yields one correct answer, one wrong answer and one invalid answer, for an accuracy of 1/3. The fixture counts characters and sets `fixture_only` to true. Exclude these records from benchmark results.

## Run Qwen3 on GSM8K

Create a separate Python 3.11 environment for this harness. Its [dependencies](../pyproject.toml) use Transformers 4.x, while v68 uses 5.x. Installation and the first run require network access to download packages, public data and weights.

```bash
python3.11 -m venv .venv/baseline
source .venv/baseline/bin/activate
python -m pip install -e '.[hf]'
python -m voc_baseline --config configs/gsm8k_smoke.json --limit 1 --output outputs/gsm8k-one-001
python -m voc_baseline --config configs/gsm8k_smoke.json --output outputs/gsm8k-dev-001
```

Inspect the one-question output before running the 20-question development sample. The backend selects CUDA, Apple MPS or CPU in that order. Other model families require a prompt and generation adapter.

The training split uses a hash of normalized question text so that prefixes of the same problem stay together. For a full GSM8K test run, copy [the smoke configuration](../configs/gsm8k_smoke.json) and set `purpose` to `evaluation`, `data.split` to `test`, `data.partition` to `all` and `data.limit` to `null`. Select budgets and other settings on training or validation data before using the test split.

## Optional full MATH-500 run

The [legacy configuration](../configs/math500_eval.json) evaluates all 500 test questions at three budgets. This is a separate experiment from the four cohorts in the final v68 report. Keep the baseline environment active and install the optional math grader.

```bash
python -m pip install -e '.[hf,math]'
python -m voc_baseline --config configs/math500_eval.json --output outputs/math500-eval-001
```

## Inspect the outputs

| File | What to check |
|---|---|
| `manifest.json` | Effective configuration, model and dataset revisions, sample IDs, package versions, prompt, cost conventions, source hash and completion status. |
| `records.jsonl` | One row per problem, budget and seed. Inspect both generation stages, token IDs, scores, errors and costs. Invalid answers and failed attempts stay in the accuracy denominator. |
| `summary.json` and `summary.csv` | Per-budget accuracy, error counts and costs. Check `fully_measured_attempts` before interpreting token and inference-time means. A failed call may have consumed unmeasured compute. |

A true `score_ready_for_reporting` flag means the real-model run has the expected number of attempts for that budget and no runtime or grading errors. Review the records before reporting results. The first inference can include initialization overhead. For uncertainty estimates, resample whole questions and keep all seeds for each question together.

## References

- [Qwen thinking-budget example](https://github.com/QwenLM/Qwen3/blob/main/docs/source/getting_started/thinking_budget.md)
- [Qwen3-0.6B model card and sampling guidance](https://huggingface.co/Qwen/Qwen3-0.6B)
- [Transformers 4.57.1 generation API](https://huggingface.co/docs/transformers/v4.57.1/en/main_classes/text_generation)
- [GSM8K dataset](https://huggingface.co/datasets/openai/gsm8k)
- [MATH-500 dataset](https://huggingface.co/datasets/HuggingFaceH4/MATH-500)
- [Math-Verify](https://github.com/huggingface/Math-Verify)
