# Deterministic and stochastic action gating with fixed Q

The frozen Qwen3-0.6B and B4000-D24-seed42 checkpoint are untouched. The held-out panel consists of 128 ASDiv numeric problem groups and 2 seeds on Apple M2 Pro. The 256 states produce 1792 timed deployment paths and 170 independent mechanism branches.

Fit the separate gate on 192 seen development questions and 1,218 independent branches. Use five question-grouped folds, action-specific ridge models for paired correctness uplift and incremental output tokens, and frozen cost and risk thresholds. Restrict stochastic draws to scores within 0.025 of the deterministic choice. All four original actions remain feasible under the original budget rules.

In development, the selected deterministic gate has zero accuracy change and saves 0.77% complete generation. Even a hindsight selection of the observed action menu, at a higher correct count, saves at most 29.98% from the 256-token checkpoint. The comparator with a 64-token prefix and bounded first answer directly tests the short-path lever.

| Policy | Accuracy (%) | Complete generated tokens per question | Measured wall seconds per question |
| --- | ---: | ---: | ---: |
| Deterministic gate | 76.95 | 628.17 | 3.389 |
| Randomized gate | 76.95 | 628.17 | 3.442 |
| Same-Q greedy | 76.95 | 631.49 | 3.384 |
| Fixed Softmax | 78.12 | 714.10 | 3.771 |
| Fixed STOP | 75.78 | 431.29 | 1.884 |
| Original70 | 80.47 | 500.97 | 2.554 |
| Bounded short path (v19) | 80.08 | 328.13 | 1.918 |

At 3.389 matched measured seconds per question, randomized minus deterministic is -0.04 percentage points with 95% interval [-0.23, +0.07]. Matching uses complete batch mixtures with the executed STOP anchor and costs alone.

The risk gate admits several candidates in 37 states, but its minimum post-filter gap of 0.0436 exceeds the 0.025 near-tie threshold. Both gates choose identical actions and generate identical token IDs throughout. The matched point difference follows from the timing measurements and STOP mixture.

| Policy versus Original70 | Accuracy change (pp) | Complete generated token saving |
| --- | ---: | ---: |
| Deterministic gate | -3.52 [-5.86, -1.17] | -25.39% |
| Randomized gate | -3.52 [-5.86, -1.17] | -25.39% |
| Bounded short path (v19) | -0.39 [-3.91, +3.52] | 34.50% |

The independent action contrasts, per-seed gate results, transition counts, cost prediction errors, and runtime scope are in the audit. The held-out cross-model gate passed: False.

- [Audit](../outputs/stochastic-action-gate-v1-metal/AUDIT.json)
- [Frozen gate and cross-validation](../research/stochastic_voc/action-gate-v1/frozen/DEVELOPMENT.json)
- [Finite development action menu](../research/stochastic_voc/action-gate-v1/DEVELOPMENT_ACTION_MENU_BOUND.json)
- [Held-out registration](../research/stochastic_voc/action-gate-v1/REGISTRATION.json)
