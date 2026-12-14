# Predicting the utility of stochastic action selection

We revisit the earlier five-budget measurements with a predictor for the
complete utility curve over seven fixed Softmax temperatures. The targets
are the measured utility differences relative to zero temperature. A
regularized linear model uses log training size and log inference budget,
with a separate variant adding training-side action-advantage error. Each
fit excludes two execution budgets and the held questions. The paired
intervals resample questions while retaining the earlier model fits.

| Held configurations | Fit cases | Held cases | Greedy regret | Training-constant regret | Budget-and-size regret | Utility gain over the constant |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Budgets 1,000 and 4,000 | 27 | 18 | 0.02327 | 0.02551 | 0.01634 | +0.00918 [−0.01076, +0.02914] |
| Budgets and disjoint fitting streams | 27 | 6 | 0.03670 | 0.01844 | 0.01831 | +0.00014 [−0.02521, +0.02402] |
| Budgets, fitting streams and training scale 96 | 18 | 6 | 0.03670 | 0.01844 | 0.01432 | +0.00412 [−0.02011, +0.02708] |

Regret uses the best observed single temperature for each held
configuration. The training-constant policy selects one temperature per
training fold, and uses it for every held configuration in that fold.
Adding training-side advantage error leaves the budget-and-size
recommendations identical on these comparisons. The reliability-only rule
gives lower utility with disjoint fitting streams. The budget-and-size
rule also uses more generated tokens than greedy on each held panel, so
these utility comparisons do not match actual compute.

This reanalysis uses 32 earlier questions in separate fit and evaluation
folds. It measures configuration transfer within the previously acquired
action bank. A stable predictive law needs larger prospective cohorts and
budget and model settings that were absent from the development process.

A separate leave-one-budget-out screen evaluates all five budgets using
the independent fitting streams. Choosing temperature by the lower
quartile of a question-bootstrap utility prediction gives regret
0.02480, compared with 0.03536 for the fitted constant. The gain is
+0.01057 [−0.00656, +0.02893]. When the training size is also held out,
the lower-quartile rule gives regret 0.03044 and the fitted constant
gives 0.02455. Its gain is −0.00589 [−0.03056, +0.01861]. The two
conditions still share 32 question identities across configurations.

- [Source-verified transfer audit](../artifacts/stochastic-budget-utility-surface-transfer/AUDIT.json)
- [Fitting and exclusion protocol](../artifacts/stochastic-budget-utility-surface-transfer/REGISTRATION.json)
- [Leave-one-budget-out uncertainty screen](../artifacts/stochastic-budget-uncertainty-temperature/AUDIT.json)
