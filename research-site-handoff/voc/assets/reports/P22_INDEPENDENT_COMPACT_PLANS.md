# Arithmetic and compact reasoning on the preregistered MathQA cohort

512 questions and 1024 paired states. The method measures both policies on 196 selected question-seed states.

Accuracy **64.65% → 65.63%**. Paired change +0.98 points [-1.56, +3.42]. By seed +2.54, -0.59 points.

Complete generated output **933.25 → 634.56 tokens** per question. Savings 32.01% with a 95% interval [+29.07, +34.96]%.

The replacement-path wall time is 499.28 seconds compared with 1344.38 seconds across the same paired selected states. Query encoding is 90.73 seconds, measured separately.

The forecast gives 598.12 tokens per question, with 45.47% WAPE.

- [Primary audit](../outputs/stochastic-mathqa-program-risk-confirm-v1-metal/AUDIT.json)
- [Locked addendum](../research/stochastic_voc/mathqa-program-confirm-v1/COMPACT_REASONING_ADDENDUM.json)

## Why the accuracy gain varies by seed

All 196 replacement states were independently regraded. Among the 86 states whose compact answer hits its cap, Original70 answers 47 correctly and the compact path answers 22 correctly. Among the 109 states that produce a complete box before the cap, both paths answer 81 correctly. The last state ends with EOS and is correct only on the compact path.

Replacing cap-reaching decisions with Original70 after paying for the compact attempt recovers accuracy on this cohort in a retrospective token replay. It saves 21.65% of output against the compact-study controls. The analogous replay on the original 400 development questions reduces accuracy on the second seed by six responses. The replay observes full executions and does not measure the rescheduled wall time.

- [Independent regrading](../outputs/stochastic-mathqa-program-risk-confirm-v1-metal/RECHECK.json)
- [Retrospective two-panel comparison](../outputs/stochastic-mathqa-program-coverage-v1-development/DUAL_PANEL_SCREEN.json)

## Descriptive results across benchmarks

Using the earlier short-path results on the 224-question mixed panel and the 384-question AllArith replication, and the arithmetic rule on 512 MathQA questions, the three frozen evaluations cover 1,120 distinct question IDs. The pooled arithmetic uses the sum of all 2,240 question-seed outputs. Correctness rises from 1,727 to 1,775 of 2,240 states (+2.14 points), and generated tokens fall from 1,488,545 to 985,521 (33.79%). The summary applies the previously evaluated strategy for each benchmark and is descriptive of this workload mix.

- [Mixed dataset audit](../outputs/stochastic-evidence-restart-v24-mixed224-metal/AUDIT.json)
- [AllArith audit](../outputs/stochastic-v60-scale-confirm-v1-metal/AUDIT.json)
