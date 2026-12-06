# v68 leaderboard on MATH-500

[Open the interactive leaderboard](V68_LEADERBOARD.html) to explore the MATH-500 studies and the team's separate MMLU-Pro and TabMWP paper comparisons. Open the HTML file in a browser to use the filters and inspect individual methods.

Frozen Qwen3-0.6B on the local Apple GPU, FP16. Each question was solved with two paired seeds. Rank is by observed accuracy. Tied policies share a rank. Generated tokens include thinking, answer and final readout. Wall time includes controller overhead.

## Independent replication · 123 questions

| Accuracy rank | Policy | Correct / attempts | Accuracy | Generated tokens / attempt | Wall seconds / attempt |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | Early exit disabled (512-token answer cap) | 112/246 | 45.53% | 464.53 | 12.04 |
| 2 | v68 token-first | 102/246 | 41.46% | 393.64 | 10.53 |
| 3 | Random stopping | 101/246 | 41.06% | 400.80 | 10.25 |

The two stopping policies met the 5% generated-token tolerance. The paired v68-minus-random accuracy difference was +0.41 percentage points (95% interval −3.66 to +4.47). [Replication results](../../results/v68-random-stop-replication/test/RESULTS.md)

## Both randomized-stopping studies · 223 questions

![Accuracy, generated tokens and wall time for the three policies over 223 MATH-500 questions](V68_LEADERBOARD.png)

| Accuracy rank | Policy | Correct / attempts | Accuracy | Generated tokens / attempt | Wall seconds / attempt |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | Early exit disabled (512-token answer cap) | 203/446 | 45.52% | 471.63 | 12.32 |
| 2 | v68 token-first | 183/446 | 41.03% | 397.72 | 10.73 |
| 3 | Random stopping | 176/446 | 39.46% | 408.87 | 10.65 |

These descriptive totals cover the original 100 questions and the independent 123-question replication. Means weight each solve equally. The decision to replicate followed the first study. [Initial randomized-stopping study](../../results/v68-randomized-stopping/test/RESULTS.md) · [Replication](../../results/v68-random-stop-replication/test/RESULTS.md)

## Development-selected fixed cap · 100 other questions

| Accuracy rank | Policy | Correct / attempts | Accuracy | Generated tokens / attempt | Wall seconds / attempt |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | v68 token-first | 84/200 | 42.00% | 389.75 | 9.60 |
| 2 | Fixed answer cap 384 | 76/200 | 38.00% | 398.86 | 9.42 |

The 384-token answer cap was selected on 24 development questions. The test accuracy difference was +4.00 percentage points (95% interval −1.00 to +9.00). [Fixed-cap results](../../results/v68-fixed-budget-transfer/test/RESULTS.md)

## Three v68 modes and baselines · 50 other questions

| Accuracy rank | Policy | Correct / attempts | Accuracy | Generated tokens / attempt | Wall seconds / attempt |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | v68 balanced | 49/100 | 49.00% | 455.40 | 9.86 |
| 1 | Early exit disabled (512-token answer cap) | 49/100 | 49.00% | 461.34 | 9.51 |
| 1 | v68 accuracy-first | 49/100 | 49.00% | 461.34 | 9.98 |
| 4 | v68 token-first | 47/100 | 47.00% | 395.65 | 8.39 |
| 5 | Fixed answer cap 256 | 34/100 | 34.00% | 309.74 | 6.14 |
| 6 | Confidence early stopping | 7/100 | 7.00% | 106.85 | 2.04 |

[Six-policy results](../../results/v68-math500-20261203/holdout/RESULTS.md)

The team also published a development leaderboard for MMLU-Pro and TabMWP with Original70 as a reference. [Panfeng’s development leaderboard](https://github.com/kerwinchen021/voc-llm-reasoning/blob/7ab85d885d0f7b6b1d67e468a0409eb43c3e3702/results/dev_qwen3_0.6b_table.md)
