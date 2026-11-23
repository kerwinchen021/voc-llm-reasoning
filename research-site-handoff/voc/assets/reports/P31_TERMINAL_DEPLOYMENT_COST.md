# When training a terminal selector pays off

The 512-question MathQA comparison runs terminal policies on the same
previously paid reasoning prefixes. Fixed VERIFY uses 0.0582 seconds per
question and reaches 66.70% accuracy. The fitted Softmax uses 0.0789 seconds
and reaches 65.33%. Fixed VERIFY gains 1.37 percentage points [0.63, 2.15]
and saves 0.0207 seconds per question [0.0161, 0.0255]. The intervals retain
both inference seeds and both continuation draws within the original batch.

The training data for the fitted gate contain 368 paid terminal branches
on 184 earlier states. The saved branch ledgers record 13,092 generated
tokens and 167.36 seconds of batch execution time. These totals account
for added action generation. Previously acquired common prefixes and CPU
fitting costs are separate components.

At the observed accuracy and observed deployment times, the fixed terminal
action has the lower cost across workload sizes. Charging the measured
added acquisition to the fitted gate gives an incremental elapsed-work
subtotal of 167.36 + 0.020695 × M seconds for a workload of M questions, with
common inference and Q costs canceled. At 10,000 questions, the subtotal is
374.31 seconds if per-question time remains constant. Reusing the data makes
acquisition sunk and leaves the observed per-question advantage in place.

| Comparator | VERIFY accuracy gain, pp | VERIFY time saved per question |
| --- | ---: | ---: |
| RESTART | +1.37 [0.34, 2.39] | 0.0365 s |
| Fixed 50/50 | +1.17 [0.49, 1.90] | 0.0212 s |
| Fitted greedy | +0.78 [−0.05, 1.66] | 0.0291 s |
| Fitted Softmax | +1.37 [0.63, 2.15] | 0.0207 s |

This is an empirical deployment comparison on one activated state
distribution. A predictive training–inference allocation rule still
requires prospectively measured acquisition and inference curves across
training scales, budgets and base models.

- [Paired deployment-cost audit](../outputs/stochastic-mathqa-validation-stochastic-rescues-v1-metal/DEPLOYMENT_COST_AUDIT.json)
- [Measured action comparison](P28_MEASURED_STOCHASTIC_RESCUES.md)
