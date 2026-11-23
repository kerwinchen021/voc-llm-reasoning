# Numeric guard and independent MathQA transfer

400 official-test MathQA word problems with five distinct scalar options. Each problem runs with two paired seeds on Qwen3-0.6B FP16.

| Policy | Accuracy | Generated tokens per question | Amortized wall seconds |
| --- | ---: | ---: | ---: |
| Original70 | 64.62% | 929.79 | 5.978 |
| Guarded short path | 49.12% | 376.61 | 1.458 |

Paired accuracy change -15.50 points [-19.63,-11.25]. Token savings 59.50%. Measured wall-time savings 75.62%.

## Transferred complete-output cost forecasts

| Forecast | Predicted tokens | Actual tokens | WAPE |
| --- | ---: | ---: | ---: |
| query only | 332.06 | 376.61 | 22.99% |
| checkpoint | 309.12 | 376.61 | 25.77% |
| allarith calibrated query | 267.85 | 376.61 | 32.38% |
| allarith calibrated checkpoint | 250.77 | 376.61 | 35.76% |

The arithmetic guard retains the reported scalar in 0 measured states, with 0 correct outcomes restored and 0 changed to incorrect.

- [Primary audited result](../outputs/stochastic-roundoff-mathqa-v1-metal/AUDIT.json)
- [Registered protocol](../research/stochastic_voc/roundoff-mathqa-v1/REGISTRATION.json)
- [MathQA author paper](https://aclanthology.org/N19-1245/)
