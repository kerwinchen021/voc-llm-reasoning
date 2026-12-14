# MathQA development after the independent transfer

The public numeric-choice panel has 400 distinct questions and two seeds. The v62 online result used these questions as held-out evidence. Subsequent optimization uses their existing results as development data.

The Original70 control answers 517 of 800 states correctly at 929.79 generated tokens per state. Its short-path comparator answers 393 at 376.61 tokens. Of the 124 net correct outcomes lost, 94 arise among the 360 states that reach the first-answer cap without a complete box.

| Development policy | Accuracy | Generated tokens per state | Token saving vs. Original70 |
| --- | ---: | ---: | ---: |
| v62 short path | 49.12% | 376.61 | 59.50% |
| Choice-aware repair | 48.75% | 381.05 | 59.02% |
| Continue up to 64 | 51.00% | 402.89 | 56.67% |
| Continue up to 128 | 52.38% | 423.74 | 54.43% |
| Continue up to 192 | 52.62% | 441.71 | 52.49% |
| Question-only ridge router | 53.50% | 460.23 | 50.50% |
| Frozen-state kernel router | 53.00% | 433.50 | 53.38% |

Natural continuation expands the action menu using the exact saved truncated state. Both the ridge and the frozen-representation kernel estimate expected correctness and complete output cost on four folds, then choose from the measured menu on the fifth fold. Both seeds of a problem stay together. Checkpoint routing charges the 64 already generated tokens if it switches to an independent path.

The one-token choice after the archived native prefix reaches 25.12%. A separate prompt labeling the choices in advance and requesting short equations reaches 41.25% at 432.35 tokens on 400 observed questions from one seed. In those same questions, Original70 gives 61.50%.

Terminating the original solver at its first already generated numeric box gives 516 correct states and removes 0.83% of outputs in a retrospective token replay.

## Token-cost prediction

The cross-domain ASDiv predictor has 22.99% WAPE on the fixed v62 MathQA policy. On the same 400 development questions, group cross-validation of a MathQA question-only ridge model gives 19.53% WAPE. The explicit clipping mixture gives 19.58%.

- [Continuation audit](../outputs/stochastic-mathqa-continuation-v1-development/AUDIT.json)
- [Question-only and checkpoint routing](../outputs/stochastic-mathqa-continuation-v1-development/QUERY_PLAN_AUDIT.json)
- [Frozen-representation routing](../outputs/stochastic-mathqa-state-kernel-v1-development/AUDIT.json)
- [MathQA cost-model audit](../outputs/stochastic-mathqa-continuation-v1-development/CENSORED_COST_AUDIT.json)
- [Independent MathQA transfer](P19_NUMERIC_GUARD_AND_MATHQA.md)

## Verified arithmetic retrieval

The option-likelihood projection from the first 192 paid answer tokens reaches 43.09% on 608 original STOP states. Original70 reaches 65.13% on those states.

The arithmetic index holds 4,944 train-split programs that reproduce their published numeric answer exactly. Query-time retrieval searches the same number of visible quantities and excludes exact number-masked body aliases. It evaluates the retrieved program on the new operands. A proposed result must match a listed option. The frozen reasoner and Original70 remain the fallback.

The five-fold development gate uses the most token-saving training-side thresholds for which both seeds improve. On the held fold predictions combined, the symbolic action handles 103 of 400 questions. The full policy gains 3.12 accuracy points and saves 23.76% generated tokens. The two seed panels gain 11 and 14 correct states.

- [Grouped arithmetic-gate evaluation](../outputs/stochastic-mathqa-program-retrieval-v1-development/GROUPED_GATE_AUDIT.json)
- [Numeric projection audit](../outputs/stochastic-mathqa-numeric-projection-v1-development/AUDIT.json)
- [MathQA author paper](https://aclanthology.org/N19-1245/)

## Arithmetic and compact reasoning

Adding exact square roots, bounded integer combinatorics and common geometric formulas expands the verified training library to 5,562 programs. With question-grouped selection of retrieval width and thresholds, the expanded arithmetic gate handles 109 questions, changes accuracy by +3.38 points, and reduces generated tokens by 25.00% on development.

A separate action selector uses the original fixed program gate. For other questions, it fits kernel ridge estimates of accuracy and complete generated tokens from the frozen reasoner's query representation, without reweighting the reasoner or its Q checkpoint. Across five question folds, the selected development configuration allows a 0.10 difference in predicted correctness and requires at least 55% predicted savings before assigning a compact plan. It yields 66.00% accuracy and 590.09 tokens per state. Its accuracy advantage is +1.38 points, with 36.54% savings. Both seeds improve.

The compact-plan thresholds and coefficients are locked in a separate addendum for the 512-question arithmetic study before those outcomes are opened. The addendum requires new paired executions on all reference questions assigned a compact plan.

- [Expanded arithmetic library](../outputs/stochastic-mathqa-program-coverage-v1-development/AUDIT.json)
- [Accuracy-constrained plan development](../outputs/stochastic-mathqa-program-risk-v1-development/AUDIT.json)
- [Prospective compact-plan addendum](../research/stochastic_voc/mathqa-program-confirm-v1/COMPACT_REASONING_ADDENDUM.json)
