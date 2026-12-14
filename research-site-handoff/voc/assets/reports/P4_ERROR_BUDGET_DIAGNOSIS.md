# Why better token estimates have not yet improved decisions

This is an exploratory diagnosis of the existing 256 training and 64 development questions. It does not fit or select a new policy, acquire GPU outcomes, or open confirmation data. The original 70-question Q checkpoint saw none of these questions. Training-side cost predictions use the first registered v7 out-of-fold partition (61011); development uses the saved model fitted on training questions.

For every non-STOP action, compare its gap to STOP. Let b=0.1/1024 be the unchanged utility cost coefficient. Recover predicted accuracy gap as predicted Q gap + b times predicted token gap. With errors measured against four paired continuations, e_U = e_A - b*e_N, hence MSE_U = MSE_A + MSE_bN - 2 E[e_A b e_N]. The cross term is retained; these are not causal attribution percentages. Average feasible contrasts within each problem before averaging problems.

| Diagnostic | Training (256) | Reused development (64) |
| --- | ---: | ---: |
| Utility-gap RMSE | 0.3251 | 0.2671 |
| Derived accuracy-component RMSE | 0.3247 | 0.2675 |
| Weighted token-component RMSE | 0.0129 | 0.0122 |
| Token-component squared error / utility squared error | 0.158% | 0.208% |
| Estimated reference mean variance / observed utility MSE | 33.85% | 47.64% |
| Variance-subtracted utility MSE | 0.06990 | 0.03736 |
| Q greedy below the four-draw empirical best | 50.39% | 50.00% |
| Two-draw winner below complementary-two-draw empirical best | 26.95% | 31.77% |

At the current utility weighting, token-prediction error is small relative to the utility-gap error; the derived accuracy component is the dominant numerical term. This does not mean token costs or latency can be ignored, nor does it establish a separate calibrated probability predictor. Improving cost WAPE alone is unlikely to fix this ranking problem.

Four-repeat reference noise is substantial. For each paired utility difference, its unbiased sample variance divided by four estimates variance of the reference mean. Subtracting this from observed squared error leaves a positive development estimate 0.03736, with a pointwise problem-bootstrap interval [0.01464, 0.06553]. The training estimate is 0.06990 [0.04949, 0.09400]. Individual estimates are not clipped. These descriptive intervals condition on saved fitted models and do not include retraining uncertainty or correct for prior inspection.

The finite-reference ranking error is not the true ranking error. Even selecting with two sampled continuations disagrees with the other two on 31.77% of development states. All six complementary splits overlap and are not independent samples. It would be wrong to label the whole 50% Q error as systematic model failure, or to claim that more repeats alone will eliminate it.

Next implication: keep the registered five-budget experiment, measure budget-dependent ranking and repeat noise, and avoid treating raw bootstrap head disagreement as a calibrated posterior. If more reference acquisition is justified, target a separately registered high-value ambiguity study; do not infer prospective sampling savings from this retrospective decomposition. No performance candidate advances from this diagnosis.

726 action contrasts were independently recomputed from raw outcomes and Q weights; maximum numerical difference was 1.03e-12. The raw data dependency is the unchanged v43 evidence archive and cost models are in the v7 archive. The current PDF remains v45; this diagnostic is queued for the next integrated evidence draft.
