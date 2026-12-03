# Evaluation

> **Status 2026-12-02 / 当前状态：** The final MATH-500 evaluation uses Zhuowei's package in [`zhuowei/`](zhuowei/):
> a frozen 50-question holdout, `score_runs.py` (accuracy, tokens, time, paired bootstrap CIs) and
> [PROTOCOL.md](zhuowei/PROTOCOL.md). Rows come from [`inference/run_math500.py`](../inference/run_math500.py). See the
> [root README](../README.md) §6.
>
> 最终的 MATH-500 评测用卓炜的 [`zhuowei/`](zhuowei/) 评测包：冻结的 50 题测试集、`score_runs.py`（准确率、token、耗时、配对 bootstrap 置信区间）和 [PROTOCOL.md](zhuowei/PROTOCOL.md)。输入行由 [`inference/run_math500.py`](../inference/run_math500.py) 生成，见[根目录 README](../README.md) §6。

## Fixed-budget harness notes / 固定预算框架说明

The fixed-budget harness in `voc_baseline/` now logs per-attempt correctness,
generated tokens across both phases, input tokens submitted to both calls,
inference duration, solver duration, and parse/runtime errors. Missing,
truncated, wrong, and runtime-failed answers all remain in the denominator.
Costs of failed calls may be incomplete and are explicitly flagged; summary
cost averages identify the number of fully measured attempts. Grading or
runtime errors prevent a run's score from being marked ready for reporting.

GSM8K uses exact numeric/rational comparison after extracting the final box,
GSM-style final delimiter, or a bare number. It never searches reasoning for
the gold value. MATH-500 uses the optional upstream Math-Verify package for
symbolic equivalence, plus normalized exact text for textual answers. The
upstream integration has not been exercised here. An unparseable gold is
flagged, not silently treated as a valid incorrect answer.

Only the final-answer phase is scored. The output format is deliberately
explicit; inspect invalid answers on validation data before freezing it.
Multi-seed accuracy is pooled over attempts, not an uncertainty estimate.
No confidence interval, normalized scalar cost, calibration metric, or
oracle regret computation has been implemented yet.

The final project evaluation still requires:

Final evaluation must include held-out GSM8K and MATH-500 problems.

Report answer accuracy against total measured inference cost, action-value
calibration, and regret relative to an offline rollout-based oracle.
Declare the oracle's candidate actions, continuation policy, sampling
budget, cost definition, and estimation uncertainty.

Track generated tokens, tool usage, controller overhead, final-answer
generation, restarts, and end-to-end latency. Keep distinct raw resource
measures as well as any declared combined cost; do not add unlike units
without an explicit normalization.

Run ablations for verification, counterfactual training, and budget
awareness. Keep model and evaluation settings comparable and document
any action/tool differences between methods.

Include every attempted example, counting missing/invalid answers as
failures rather than silently excluding them. Report parse/runtime errors
separately. No scores, plots, or empirical claims are included yet.
