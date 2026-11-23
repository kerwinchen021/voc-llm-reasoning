# Paired Qwen3-0.6B test at matched measured inference time

All three policies use the same frozen Q estimator, B4000/D24 fit seed 42 from the previous prospective study. Its SHA-256 is `fc88d21d98fc3cf89d2dda500af0b2669db2f64401db59cea237b4c0bf71c3b5`. We compare greedy, reference-weighted Softmax and fixed-temperature Softmax. Both samplers use the existing temperature 0.546282 and see the same Q scores and feasible actions. The reference-weighted policy also uses the action prior fixed on the original training subset. Fixed STOP provides the time anchor. The reference policy's deterministic mode is a secondary mechanism control evaluated with independently acquired actions.

The [author release of ASDiv](https://github.com/chaochun/nlu-asdiv-dataset) is pinned to commit `55790e5270bb91ccfa5053194b25732534696b50` and SHA-256 `8f1fe4f6d5f170ec1e24ab78c244153c14c568b1bb2b1dad0324e71f37939a2d`. The code excludes all 1,218 ASDiv-A fold IDs, normalized ASDiv-A and SVAMP body aliases, and matching question signatures from prior project artifacts. Remaining groups use a public hash ordering with one numeric problem per number-masked body group. The CUDA and Apple Metal slates have disjoint IDs and body groups. Exposure audits document the filter and ordering. Reasoner pretraining exposure is unknown.

Each question batch has eight questions and two prefix seeds. Every method commits its decision before action outputs. All selected actions execute in independently randomized arm order on identical prefixes and paired action seeds. Measurements include blocking model execution, prefix generation, eligibility and selector time. They exclude loading, warm-up, grading, and extra audit continuations. Submitted input and complete generated tokens are separate observations. Equivalent actions may produce different exact token draws when batched beside other requests, so we audit same-action token parity and correctness.

The target is the smallest observed mean latency of the three policies. The matched operating points interpolate between a policy's executed batches and the same executed fixed STOP anchor. The weights follow measured time alone. They represent an expectation over complete batches. We bootstrap complete eight-question blocks keeping both seeds together, redoing the time match in each draw. The gate for expansion requires positive accuracy differences in both seed panels and simultaneous 95% lower bounds above zero against both controls. The declared audit enforces overlap and token parity as well.

For each question's first prefix seed, we separately acquire two new continuations for each feasible action. The action choices and reference seeds remain independent. Original utility is correctness minus 0.1 times the incremental output in units of 1,024 tokens. Preregistered conditions compare states where greedy selects CONTINUE with the other multi-action states, and states with bootstrap-head disagreement with states with unanimous heads. Subgroup intervals are pointwise.

## Previously collected GSM8K timing check

As a retrospective analysis of the already observed 48-question P7 panel, using the same one Q fit, matching the methods at 17.50 measured sequential execution-component seconds per question estimates 76.25% accuracy for reference-weighted Softmax, 75.00% for greedy and 75.57% for fixed Softmax. The paired point differences are +1.25 and +0.68 points. Both intervals include zero. This uses previously collected outcomes and a separate sequential timing convention from the new batch study. The ASDiv protocols and outcome-blind timing rule are fixed independently of this check.

- [Historical matched-time diagnostic](../work/p12-retrospective-p7-timing.json)
- [128-question CUDA protocol](../research/stochastic_voc/matched-randomness-v1/REGISTRATION.json)
- [64-question Metal protocol](../research/stochastic_voc/matched-randomness-v1-metal/REGISTRATION.json)

## Independent Apple Metal result

On the disjoint 64-problem ASDiv panel, 128 paired states on the Apple M2 Pro
produce 512 actual timed policy executions and 410 independent forks. The
same pinned Qwen3 weights are loaded in FP16 using MLX 0.32.4 and MLX-LM 0.32.2.

| Policy | Correct | Measured seconds per question | Generated tokens per question |
| --- | ---: | ---: | ---: |
| Reference-weighted Softmax | 105/128 | 3.223 | 610.80 |
| Greedy | 100/128 | 3.346 | 613.42 |
| Fixed-temperature Softmax | 104/128 | 3.479 | 689.90 |
| Fixed STOP | 103/128 | 1.786 | 416.25 |

At the common measured mean time of 3.223 seconds per question, the expected
accuracies are 82.03%, 78.31%, and 81.13% for the reference-weighted sampler,
greedy, and fixed-temperature Softmax respectively. The sampler's differences
are +3.72 points against greedy with simultaneous 95% interval [−1.56, +8.20],
and +0.90 points against fixed Softmax [−2.87, +4.50]. The first seed ties both
controls after time matching. The second is +7.78 and +1.95 points. Same-action
pairs match exact generated token IDs in 135/195 cases and correctness in
191/195. The deployment effect is not attributable to action selection alone
for every paired path under different batched schedules.

Independent references yield +0.0724 of relative Q-error correction against
+0.0922 of sacrificed estimated utility, net −0.0198 with 95% interval
[−0.0549, +0.0104]. The reference mode comparison is −0.0039 [−0.0331, +0.0248].
The 20 greedy-CONTINUE cases have net −0.0203. Compared with the 43 other
multi-action cases, the difference is −0.0002 [−0.0788, +0.0618]. Head
disagreement cases are +0.0390 relative to unanimous cases in the net gain
of randomizing, with interval [−0.0255, +0.1216]. These data do not identify
a subgroup with repeatable positive stochastic utility.

- [Independent Metal audit](../outputs/stochastic-matched-randomness-v1-metal/AUDIT.json)
- [Difference between groups](../outputs/stochastic-matched-randomness-v1-metal/SUBGROUPS.json)

## Primary RTX 3090 result

The disjoint CUDA panel evaluated 128 ASDiv questions, 256 paired states,
1,024 real timed policy paths, and 808 independent reference continuations.
Both seeds used the same frozen reasoner, Q estimator, and eligible action
set for every timed policy.

| Policy | Correct | Measured seconds per question | Generated tokens per question | Expected accuracy at 3.505 seconds |
| --- | ---: | ---: | ---: | ---: |
| Reference-weighted Softmax | 214/256 | 3.505 | 618.97 | 83.59% |
| Greedy | 220/256 | 3.540 | 620.41 | 85.79% |
| Fixed-temperature Softmax | 217/256 | 3.725 | 725.59 | 84.16% |
| Fixed STOP | 207/256 | 2.306 | 428.40 | — |

The sampler is −2.20 pp versus greedy and −0.57 pp versus fixed Softmax at
matched wall time. The simultaneous 95% intervals are [−6.03, +1.88] and
[−4.14, +2.85] pp. Seed-specific effects versus greedy are +0.24 and −4.62
pp. Same-action token parity is 297/362, and correctness agrees in 356/362
pairs. The exact parity and accuracy stability gates remain below their
registered thresholds. The Apple Metal panel points in the opposite direction
on matched-time accuracy, with confidence intervals that encompass parity.

Across 128 independent reference states, the sampler recovers 0.0775 in
relative Q error at a sacrifice of 0.0910 in predicted utility. The net is
−0.0135 with 95% interval [−0.0381, +0.0103]. Its independent net utility
versus its own deterministic mode is −0.0087 [−0.0270, +0.0100]. In 35
states where greedy selected CONTINUE, the sampler saves 162.61 incremental
tokens [123.65, 200.69 fewer] while changing accuracy by −1.27 pp
[−5.53, +2.82]. It adds 58.75 tokens in the other 91 multi-action states.
The difference in utility effects between these two groups is +0.0234
[−0.0273, +0.0757]. The difference between head disagreement and unanimity
is −0.0349 [−0.0929, +0.0179], opposite the Metal point estimate. These data
identify a cost-saving regime in the conditional reference and support
continued single-model work on predicting when it also preserves accuracy.

The registered scientific run completed with zero reported errors. A missing
transitive source dependency was fixed during launch preflight. The monitoring
connection dropped during the experiment and was recovered while the original
process continued. The final archive matches its recorded SHA-256. Independent
reconstruction on macOS required float comparisons within 1e-12 for sampled
probabilities and confidence diagnostics. The maximum observed absolute
difference was 3.89e-15 and sampled actions, RNG IDs, record counts, grades,
and token ledgers all passed their exact checks. The provider accepted idle
inactivation after retrieval and retained Panfeng and its disk.

- [Primary CUDA audit](../outputs/stochastic-matched-randomness-v1-shared-61324302/AUDIT.json)
- [CUDA conditional contrasts](../outputs/stochastic-matched-randomness-v1-shared-61324302/SUBGROUPS.json)
- [Portable audit receipt](../outputs/stochastic-matched-randomness-v1-shared-61324302/PORTABLE_AUDIT_RECEIPT.json)
- [Retention and stop receipt](../outputs/stochastic-matched-randomness-v1-shared-61324302/COMPLETION.json)

## Retrospective cross-runtime rule screening

The independent branches support a retrospective transfer screen across the 64 Metal and 128 CUDA questions. Thresholds and reference-policy choice use one runtime only. No candidate using direct Q margin or the margin normalized by head dispersion meets the source requirement of positive accuracy on both independent replicate draws and lower generated output. The source-selected policy retains greedy in each direction. These estimates use observed branch outputs and do not time the derived rules.

Always selecting STOP in place of greedy CONTINUE changes expected accuracy by −1.56 points on Metal and −0.39 on CUDA across all questions. It saves 99.58 and 101.82 generated tokens per question, respectively. Both comparisons retain VERIFY and RESTART when selected by greedy.

- [Cross-runtime rule screen](../outputs/stochastic-matched-randomness-v1-metal/CROSS_RUNTIME_RULES.json)

### Forecasting cost for each feasible action

On 1,218 independently executed branches, estimating finalization and intervention costs by action transfers between the two question panels. WAPE falls from 32.86% to 14.23% when training on Metal and evaluating on CUDA. The reverse transfer gives 32.59% to 14.09%. Aggregate prediction bias after the stage decomposition is +1.70% and −3.45%.

A calibrated answer-correctness predictor improves Brier score from 0.303 to 0.161 and from 0.269 to 0.156 relative to the probability reconstructed from raw Q and token price. Predicting paired accuracy gains remains harder. The held-out squared errors are 0.1610 versus 0.1612 for a zero-change predictor in one direction, and 0.1351 versus 0.1348 in the other. The price-adjusted and calibrated gates each retain the original decisions under the two-reference-draw accuracy rule on both source panels.

- [Cross-runtime action cost](../outputs/stochastic-matched-randomness-v1-metal/CROSS_RUNTIME_ACTION_COST.json)
- [Token-price decision screen](../outputs/stochastic-matched-randomness-v1-metal/CROSS_RUNTIME_ACTION_PRICE.json)
- [Correctness calibration](../outputs/stochastic-matched-randomness-v1-metal/CROSS_RUNTIME_CALIBRATED_GATE.json)
- [Paired action-gain forecasting](../outputs/stochastic-matched-randomness-v1-metal/CROSS_RUNTIME_ACTION_UPLIFT.json)
