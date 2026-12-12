# MATH-500 online comparison with DEER and Dynasor-CoT

Retrospective evaluation of the same 50 MATH-500 questions used in the original holdout. The two seeds, 103303 and 103307, give 100 paired attempts per method.

Qwen3-0.6B · Apple M5 · MPS FP16. External methods allow up to 1,024 native reasoning tokens and charge all generated trial answers, including unsuccessful probes. Both archived references allow 64 thinking tokens followed by a 512-token answer stage. The comparison measures complete configurations. Wall time includes probe prefills and controller work where used. The reference runs were timed separately on the same stack.

## Measured results

| Method | Correct / attempts | Accuracy | Generated tokens / solve | Input + generated tokens / solve | Wall seconds / solve | Stopping-rule seconds / solve |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v68 · token-first | 47/100 | 47.0% | 395.65 | 673.93 | 8.388 | 0.297 |
| Full 512 · no early exit | 49/100 | 49.0% | 461.34 | 739.06 | 9.508 | 0.000 |
| DEER · λ = 0.95 | 52/100 | 52.0% | 776.34 | 3,081.31 | 22.065 | 0.989 |
| Dynasor-CoT · I = 64, k = 3 | 23/100 | 23.0% | 313.07 | 1,917.63 | 8.772 | 1.212 |

## Paired differences against frozen v68 token-first

Each estimate shows the method minus v68 for accuracy, or the percentage saved relative to v68 for costs. The scorer bootstraps 50 questions 2,000 times, carrying both seeds together in every draw. Brackets give paired 95% intervals.

| Method | Accuracy difference (pp) | Generated tokens saved (%) | Input + generated tokens saved (%) | Wall time saved (%) |
| --- | ---: | ---: | ---: | ---: |
| Full 512 · no early exit | +2.00 [-2.00, +6.00] | -16.60 [-26.47, -8.98] | -9.66 [-14.95, -5.37] | -13.36 [-23.21, -5.56] |
| DEER · λ = 0.95 | +5.00 [-4.00, +14.00] | -96.22 [-118.97, -76.37] | -357.22 [-431.41, -293.37] | -163.06 [-199.60, -131.37] |
| Dynasor-CoT · I = 64, k = 3 | -24.00 [-35.00, -14.00] | +20.87 [+7.24, +33.29] | -184.54 [-241.45, -132.20] | -4.58 [-26.07, +14.30] |

## Trial-answer costs

| Method | Native tokens / solve | Probes / solve | Generated probe tokens / solve | Policy-triggered stops |
| --- | ---: | ---: | ---: | ---: |
| DEER · λ = 0.95 | 763.48 | 2.96 | 12.86 | 52/100 |
| Dynasor-CoT · I = 64, k = 3 | 290.56 | 4.54 | 22.51 | 100/100 |

[Protocol](PROTOCOL.md) · [Scored attempts](report/per_attempt.csv) · [Paired estimates](report/summary.json) · [Run and token audit](audit.json)
