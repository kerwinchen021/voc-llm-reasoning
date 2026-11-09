# Zhuowei's evaluation

The `codex/zc-evaluation` branch adds a MATH-500 comparison and a GSM8K counterfactual supervision ablation. The comparison applies frozen GSM8K-trained policies to MATH-500 and measures accuracy and inference cost on the same problems.

## MATH-500

Run these commands from the repository root with Python 3.11. The two inference commands download the pinned dataset and Qwen3-0.6B weights on first use. The baseline uses 256- and 768-token reasoning caps. All methods allow up to 4096 tokens for the final answer.

```bash
python -m pip install -e '.[hf,math,controller,analysis]'
python -m unittest discover -s tests -p 'test_math*.py' -v

python -m voc_baseline --config configs/math500_full_answer_eval.json --output outputs/zc-math-base
python -m voc_controller compare --config configs/math500_compare.json \
  --models artifacts/gain-study-20261109/run/models/gain-cost-0.1.json \
           artifacts/gain-study-20261109/run/models/confidence-0.1.json \
  --self-assess --output outputs/zc-math-policies

python -m scripts.report_math500 --baseline outputs/zc-math-base \
  --comparison outputs/zc-math-policies --output outputs/zc-math-report
```

The policy run evaluates fixed actions, the frozen gain/cost Controller, confidence-based stopping and the team's single-call SelfAssess baseline. Each policy chooses once per question. SelfAssess includes its control call in the cost.

`methods.csv` gives accuracy, mean generated tokens, solver time, tool use and controller time. `accuracy_cost.png` plots the methods and `inputs.json` identifies the runs. The reporter checks the problem IDs, dataset revision, model, prompt, sampling settings, grader version and comparison input hashes. Invalid answers count as failures. The latency panel requires matching recorded GPU models. The CSV retains each run's measured times.

Both commands use the same MATH-500 data profile. For a small evaluation, copy the data profile, set its sample limit, and point a copy of the comparison config at that same file. Choose budgets and policy weights on training or validation data before evaluating MATH-500. Use new output directories for each run.

On November 9, 2026, the offline suite passed all 80 tests. A two-question synthetic test exercised both CLI entry points, the archived gain/cost and confidence models, SelfAssess, Math-Verify grading, CSV export and plotting. Full MATH-500 inference remains pending.

## Counterfactual supervision

The CPU replay compares paired and single-action training under equal per-action label counts. It reuses archived GSM8K runs with separate fitting, calibration and test questions. The two arms spend their label budgets across different numbers of fitting prefixes.

```bash
python -m scripts.zc_counterfactual_ablation \
  --training artifacts/repeat4-investment-20261109/collection \
  --comparison artifacts/compare30-20261109/raw \
  --output outputs/zc-pairing
```

The 30-question retrospective replay is complete. Its protocol, results and uncertainty estimates are in [the ablation report](ZHUOWEI_COUNTERFACTUAL_ABLATION.md).
