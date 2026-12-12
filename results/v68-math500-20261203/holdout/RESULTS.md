# v68 on MATH-500 (frozen 50-question holdout)

50 unique questions, seeds 103303, 103307, 600 real model runs. Device and precision: mps/float16. Reasoner: Qwen3-0.6B. All 100 question/seed pairs shared their thinking sample across methods.

| Method | Correct attempts | Accuracy | Generated tokens/q | Input + generated tokens/q | Wall s/q | Controller s/q | Learned or confidence STOPs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| voc_balanced | 49/100 | 49.0% | 455.40 | 733.20 | 9.864 | 0.3561 | 2/100 |
| voc_accuracy_first | 49/100 | 49.0% | 461.34 | 739.06 | 9.980 | 0.3595 | 0/100 |
| voc_token_first | 47/100 | 47.0% | 395.65 | 673.93 | 8.388 | 0.2974 | 23/100 |
| no_early_exit | 49/100 | 49.0% | 461.34 | 739.06 | 9.508 | 0.0000 | 0/100 |
| fixed_cap_256 | 34/100 | 34.0% | 309.74 | 590.42 | 6.143 | 0.0000 | 0/100 |
| confidence_w16_p90 | 7/100 | 7.0% | 106.85 | 389.05 | 2.037 | 0.0001 | 100/100 |

### Paired comparison against no early exit

The intervals use paired question bootstraps. Positive cost savings mean the candidate used less compute.

| Method | Accuracy difference (pp, 95% CI) | Generated token savings (%, 95% CI) | Wall time savings (%, 95% CI) |
| --- | ---: | ---: | ---: |
| confidence_w16_p90 | -42.00 [-54.00, -29.00] | +76.84 [+73.94, +79.37] | +78.57 [+75.49, +81.08] |
| fixed_cap_256 | -15.00 [-25.00, -7.00] | +32.86 [+28.74, +36.57] | +35.39 [+30.83, +39.37] |
| voc_accuracy_first | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | -4.97 [-5.56, -4.35] |
| voc_balanced | +0.00 [+0.00, +0.00] | +1.29 [+0.00, +3.60] | -3.75 [-6.29, -0.94] |
| voc_token_first | -2.00 [-6.00, +2.00] | +14.24 [+8.24, +20.93] | +11.78 [+5.27, +18.84] |

[Per-attempt scores](report/per_attempt.csv) · [Machine-readable summary](report/summary.json)
