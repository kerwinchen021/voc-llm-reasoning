# v68 on MATH-500 (development smoke)

2 unique questions, seeds 103303, 8 real model runs. Device and precision: mps/float16. Reasoner: Qwen3-0.6B. All 2 question/seed pairs shared their thinking sample across methods.

| Method | Correct attempts | Accuracy | Generated tokens/q | Input + generated tokens/q | Wall s/q | Controller s/q | Learned or confidence STOPs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| voc_balanced | 1/2 | 50.0% | 454.00 | 756.00 | 16.933 | 0.3885 | 0/2 |
| no_early_exit | 1/2 | 50.0% | 454.00 | 756.00 | 18.976 | 0.0000 | 0/2 |
| fixed_cap_256 | 1/2 | 50.0% | 326.50 | 632.50 | 12.585 | 0.0000 | 0/2 |
| confidence_w16_p90 | 0/2 | 0.0% | 100.00 | 406.00 | 3.748 | 0.0001 | 2/2 |

[Per-attempt scores](report/per_attempt.csv) · [Machine-readable summary](report/summary.json)
