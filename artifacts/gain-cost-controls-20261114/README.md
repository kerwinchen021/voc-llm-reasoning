# Training-only gain/cost decomposition

Updated 2026-11-15 01:42 UTC (2026-11-14 20:42 EST).

Six question folds on the existing 96-question training bank separate learned
versus fold-constant gain and cost estimates. Token price 0.15 and numeric
regularization 100 are retained from the original configuration. Neither
validation nor evaluation outcomes are opened by this diagnostic.

| Out-of-fold rule | Accuracy | Full tokens | Utility at price 0.15 |
| --- | ---: | ---: | ---: |
| Learned gain, learned cost | 79.69% | 496.97 | 0.72408 |
| Constant gain, learned cost | 82.55% | 575.09 | 0.74128 |
| Learned gain, constant cost | 80.73% | 482.72 | 0.73658 |
| Constant gain, constant cost | 83.07% | 570.21 | 0.74720 |

The fully constant rule chooses Fixed384 on all training questions. Learned gain
MSE is 0.06799 versus constant 0.06409; learned cost MAE is 92.56 versus constant
89.20 tokens. These diagnostics do not support either fitted predictor over its
constant reference at this training size. They do not establish that a constant
policy generalizes better.

This is exploratory development after the original freeze. The original alpha
was itself selected on training folds; these results are not an independent
estimate of the full model-selection procedure. Folds share training examples,
so no nominal iid confidence interval is reported. All per-question choices and
fold rosters are retained in `DIAGNOSTIC.json`. The frozen pilot is unchanged.
