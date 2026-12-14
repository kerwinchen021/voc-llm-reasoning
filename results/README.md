# MATH-500 results

[Offline notebook](../evaluation/replication.ipynb) · [Leaderboard](../evaluation/zhuowei/V68_LEADERBOARD.md) · [Interactive table](../evaluation/zhuowei/V68_LEADERBOARD.html) · [Replay guide](../evaluation/zhuowei/paper_baselines/REPRODUCE.md)

These four studies measure transfer and stopping behavior on subsets of MATH-500. The [paper results guide](../docs/PAPER_RESULTS.md#full-benchmarks) covers the separate full MATH-500 and GSM8K experiments.

For the interactive table, download the HTML and open it locally. All comparisons below use the same frozen Qwen3-0.6B. Each test question has two paired seeds, 103303 and 103307. A **run** is one method on one question with one seed.

## Four distinct test cohorts

| Question being tested | Questions | Runs | Main observation | Evidence |
|---|--:|--:|---|---|
| How do three controller modes compare with fixed and confidence rules? | 50 | 600 | Balanced and no early exit both scored 49%. Balanced used 1.29% fewer tokens and took slightly longer. | [Six policies](v68-math500-20261203/holdout/RESULTS.md) |
| Can token-first beat a fixed cap selected on 24 development questions? | 100 | 400 | 42% vs 38% for cap 384. The paired difference was +4.00 pp [−1.00, +9.00]. | [Matched budget](v68-fixed-budget-transfer/test/RESULTS.md) |
| Does token-first outperform a random stopping schedule at similar cost? | 100 | 600 | 40.5% vs 37.5%. The difference was +3.00 pp [−1.00, +7.50]. | [Initial comparison](v68-randomized-stopping/test/RESULTS.md) |
| Does the result hold on the remaining locally unexposed questions? | 123 | 738 | 41.46% vs 41.06%. The difference was +0.41 pp [−3.66, +4.47]. | [Independent replication](v68-random-stop-replication/test/RESULTS.md) |

These studies cover **373 distinct questions and 2,338 scored runs**. The [17-configuration comparison](v68-remaining-baselines/RESULTS.md) reuses the first 50 questions and includes previously measured policies. It is a retrospective comparison. Its 1,700 rows do not increase the number of distinct test questions. The [800 token-first records](v68-token-first-800/README.md) include 746 formal test attempts, 48 development attempts and 6 supplemental attempts.

![Generated tokens and accuracy on the original 50 and matched-budget 100 questions](v68-fixed-budget-transfer/test/accuracy-cost.png)

**Why the fixed-cap comparison matters.** Token-first could spend up to 512 answer tokens on individual problems, while the fixed rule stopped at 384. The active STOP group had five fewer correct answers. Twelve additional correct answers came from traces that finished naturally after token 384. The aggregate gain alone cannot establish that the controller chose better stopping points. [Full action breakdown](v68-fixed-budget-transfer/test/INTERPRETATION.md)

## When did stopping help or hurt?

In the 123-question replication the learned policy actively stopped 53 times. In 11 cases, continuing on the same question and seed produced a correct answer. In one case, stopping rescued an answer. Both paths failed in the other 41 cases.

| Example at seed 103307 | v68 token-first | Early exit disabled | What changed |
|---|---|---|---|
| `math500:test/algebra/351.json` | Answer 1, 70 generated tokens | Answer 2, 407 tokens | The controller stopped after four answer tokens. Continuing reached the correct answer. |
| `math500:test/intermediate_algebra/279.json` | Answer 10, 246 generated tokens | No parsed answer, 592 tokens | Early exit returned the correct answer. The longer path exhausted the answer budget. |

[Question text](v68-random-stop-replication/test/questions.jsonl) · [Paired predictions and actions](v68-random-stop-replication/test/report/per_attempt.csv) · [Two additional replay examples with traces](v68-stop-examples/RESULTS.md)

## Interpreting the measurements

- **Accuracy** counts malformed or missing answers as misses. The [grader](../evaluation/zhuowei/grading.py) uses Math-Verify. Generated tokens include thinking, answer generation and final readout. The reports also give input plus generated tokens and end-to-end time.
- **Uncertainty** uses a paired question bootstrap. Both seeds stay together. The [replication protocol](v68-random-stop-replication/PROTOCOL.md) requires a token gap within 5% and a strictly positive lower accuracy bound for the learned policy. Only the cost criterion was met. The [223-question pooled summary](../evaluation/zhuowei/V68_LEADERBOARD.md) is descriptive because the first comparison informed the decision to replicate.
- **Scope** is frozen transfer from the [MMLU-Pro and TabMWP development tasks](../controller/v68/results/dev_qwen3_0.6b_table.md). We controlled local evaluation exposure. Exposure during pretraining is unknown. Absolute latencies depend on the original Apple GPU, precision and implementation. Some multi-sample baselines spend much more compute. Compare cost alongside accuracy.
- **Provenance** is preserved in the [evaluation snapshot](https://github.com/kerwinchen021/voc-llm-reasoning/tree/5421692fe7feb8447faae89d98a05ed53e9b4741/results). The [earlier four-action study](../evaluation/zhuowei/archive/README.md) has a separate evaluation history.

The [pilot and validation logs](local-trial-logs/README.md) preserve earlier attempts, including an interrupted experiment. They do not add questions to the four formal test cohorts.

## Reproduce the analysis

Run `python3.11 scripts/summarize_replication.py` at the repository root for an offline check. The [notebook](../evaluation/replication.ipynb) also reproduces the paired confidence intervals. To grade the saved responses again or run fresh inference, follow the [archive and environment instructions](../evaluation/zhuowei/paper_baselines/REPRODUCE.md).
