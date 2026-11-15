# Full frozen-state signal check

Updated 2026-11-15 01:42 UTC (2026-11-14 20:42 EST).

The hypothesis was that retaining the complete hidden vector would recover signal
discarded by the earlier 16-component projection. All preprocessing and candidate
selection use training subsets only: six outer folds and four inner folds choose
between full-state ridge, full-state-plus-numeric ridge and a constant reference.
No validation or evaluation outcomes are opened.

| Nested outer-fold result | Full-state selection | Constant reference |
| --- | ---: | ---: |
| Gain MSE | 0.0643145 | 0.0640918 |
| Cost MAE | 87.58 | 89.20 |
| Accuracy | 82.81% | 83.07% |
| Full generated tokens | 560.44 | 570.21 |
| Utility at price 0.15 | 0.74603 | 0.74720 |

The predeclared development gate required at least 5% relative gain-MSE
improvement and positive utility difference. Actual MSE improvement is -0.35%
and utility difference is -0.00117: **the gate did not pass**. Two outer folds
selected the constant candidate directly. A small cost-MAE reduction does not
establish a gain-prediction or decision-quality improvement.

`DESIGN.json` records this development check, not a registered independent
confirmation study. `DIAGNOSTIC.json` includes every inner-fold candidate score,
outer choice, held-out roster, selected action and input/source hashes. The frozen
pilot model and results were not replaced. More training observations or a new
representation need fresh prospective validation; the old evaluation is exposed.
