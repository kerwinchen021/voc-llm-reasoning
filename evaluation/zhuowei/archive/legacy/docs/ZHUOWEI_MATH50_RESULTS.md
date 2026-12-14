# Frozen Qwen3 policies on 50 MATH-500 questions

We evaluated a fixed sample of 50 MATH-500 test questions on a Mac GPU with Qwen3-0.6B
in FP16. The first 10 questions appeared in the earlier fixed-budget pilot. The remaining
40 were selected before their outcomes were observed. All controller weights and inference
settings were fixed before evaluating those 40. [Cohort and scoring protocol](ZHUOWEI_MATH50.md)

## Accuracy and cost

| Method | Correct outcomes | Accuracy over 50 questions | Generated tokens per question | Solver seconds per question | Accuracy on the additional 40 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed-budget CoT, 256 tokens | 29/50 | 58.0% | 995.8 | 25.87 | 52.5% |
| Fixed-budget CoT, 768 tokens | 26/50 | 52.0% | 1,346.2 | 35.98 | 50.0% |
| Confidence-based early stopping | 57/100 | 57.0% | 1,253.5 | 32.75 | 52.5% |
| Single-call SelfAssess | 59/100 | 59.0% | 1,400.7 | 36.50 | 55.0% |
| Frozen VoC Controller | 61/100 | 61.0% | 1,456.0 | 37.22 | 58.8% |

Fixed-budget CoT generated one answer per question at each budget. Each decision policy chose
an action once, then received two sampled outcomes for that action. Its accuracy averages
the two scores within each question before averaging over 50 questions. The 100 outcomes
per policy share 50 questions. Generated tokens include the checkpoint and final answer.
The SelfAssess row includes its control call. Solver time includes routing, controller and tool
execution and excludes model loading and grading.

![Answer accuracy versus generated tokens on 50 MATH-500 problems](../artifacts/zc-math50/accuracy_cost.png)

The frozen VoC policy chose RESTART on 46 questions, VERIFY on two, CONTINUE on one and STOP on one.
A fixed RESTART rule also achieved 61.0%, averaging 1,470.7 generated tokens per question
compared with 1,456.0 for VoC. The equal accuracy and similar costs limit the evidence for
an advantage from choosing the action adaptively.

Relative to taking CONTINUE whenever eligible and otherwise stopping, the controller's paired accuracy difference was
+4.0 percentage points (exploratory 95% question-bootstrap interval
-4.0 to +13.0) and its mean token difference was
+101.9 per question. VERIFY was eligible on 3/50 questions. The VoC row includes
0.854 ms of mean measured controller time per
question. [All nine methods and separate tool costs](../artifacts/zc-math50/methods.csv) ·
[Results for the pilot, additional questions and pooled cohort](../artifacts/zc-math50/cohorts.csv) ·
[Per-question decisions and scores](../artifacts/zc-math50/per_question.csv)

## Action values and oracle regret

For the frozen VoC controller, the root mean squared difference between predicted action value
and observed two-repeat utility was **0.523**.
The mean absolute gap across fixed prediction bins, weighted by their state/action counts,
was **0.287** over 153 predictions.
Empirical coverage of the calibrated relative-action widths was **69.9% across 103 action comparisons**.
Utility weights every 1,024 incremental generated tokens at 0.1 units of answer correctness.

Mean regret to the best action measured on the same two repeats was
**0.113 utility units**. That oracle uses the
same outcomes to choose and score the action, which makes its score optimistic. Selecting
on one repeat and scoring on the other gave a signed gap of
**-0.074**. Two repeats give noisy action
values. [Calibration bins, rank agreement and oracle diagnostics](../artifacts/zc-math50/value_diagnostics.json)

## Grading and reproducibility

We replayed the recorded Math-Verify grading rule against the pinned official MATH-500
references for all 100 fixed-budget attempts and 306 paired
action outcomes. Invalid answers remained in the denominator. The local records contained
one invalid fixed-budget answer and five invalid action outcomes. [Grading audit](../artifacts/zc-math50/grader_audit.json) ·
[CPU reproduction instructions and raw evidence](../artifacts/zc-math50/REPRODUCE.md)

These measurements cover a 50-question sample. The GSM8K-trained policies make one decision
per question, and SelfAssess has one 64-token control-call allowance. The team studies the
training interventions separately on GSM8K. [Counterfactual supervision ablation](ZHUOWEI_COUNTERFACTUAL_ABLATION.md) ·
[Verification ablation and GSM8K results](https://github.com/kerwinchen021/voc-llm-reasoning/blob/3bbf8461524b305e2704b491bb47c8bce9502bcd/docs/GAIN_STUDY_RESULTS.md) ·
[Budget-aware and budget-blind study protocol](https://github.com/kerwinchen021/voc-llm-reasoning/blob/a74e4da7bbd6f70eae6522e7072b6278141b7136/docs/BUDGET_LARGE_PROTOCOL.md)
