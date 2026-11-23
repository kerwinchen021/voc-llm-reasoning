# Frozen v60 policy on 384 additional AllArith questions

384 questions, two new seeds, and 768 paired states on Apple Metal FP16. Confidence intervals keep both seeds and the eight questions in each timed hardware batch together.

| Policy | Accuracy | Generated tokens per question | Amortized wall seconds |
| --- | ---: | ---: | ---: |
| Original70 | 89.84% | 439.20 | 2.942 |
| Frozen v60 short path | 90.49% | 186.17 | 1.062 |

Accuracy gain +0.65 points [-1.69, +3.12]. Token saving 57.61% [+56.30, +58.85]. Wall-time saving 63.91% [+60.51, +66.80].

| Cost forecast | Expected output | Actual output | WAPE | Mean relative bias |
| --- | ---: | ---: | ---: | ---: |
| original query | 241.02 | 186.17 | 35.39% | +29.47% |
| original checkpoint | 240.97 | 186.17 | 35.67% | +29.44% |
| allarith calibrated query | 194.42 | 186.17 | 20.13% | +4.43% |
| allarith calibrated checkpoint | 195.48 | 186.17 | 20.97% | +5.00% |

The descriptive 512-question AllArith summary is +0.88 points [-1.07, +2.83], with 56.86% token savings.

- [Primary audit](../outputs/stochastic-v60-scale-confirm-v1-metal/AUDIT.json)
- [Registration](../research/stochastic_voc/v60-scale-confirm-v1/REGISTRATION.json)
