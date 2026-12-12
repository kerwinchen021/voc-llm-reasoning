# Frozen v68 and the development-selected fixed cap

The 100 fresh MATH-500 questions were paired across both seeds (103303, 103307) on mps/float16. The fixed cap of 384 was selected on 24 other questions.

| Method | Correct / attempts | Accuracy | Generated tokens / solve | Input + generated tokens / solve | Wall seconds / solve | Controller seconds / solve | Active STOPs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| voc_token_first | 84/200 | 42.0% | 389.75 | 698.32 | 9.597 | 0.2602 | 46 |
| fixed_cap_384 | 76/200 | 38.0% | 398.86 | 708.25 | 9.416 | 0.0000 | 0 |

| Paired test contrast | Estimate | 95% interval |
| --- | ---: | ---: |
| v68 minus fixed accuracy (percentage points) | +4.00 | [-1.00, +9.00] |
| Fixed minus v68 generated tokens (% of v68) | +2.33 | [-3.64, +9.73] |
| v68 minus fixed end-to-end seconds per solve | +0.18 | [-0.48, +0.79] |

The fixed cap met the cost tolerance. The accuracy interval did not establish higher accuracy for v68.

The cost gate allows the fixed cap to use 95–105% of v68's mean generated tokens. Intervals resample whole questions 20,000 times and keep both seeds and both methods together. End-to-end wall time includes controller overhead.

[Development cap selection](../dev/selection.json) · [Per-attempt scores](report/per_attempt.csv) · [Comparison data](comparison.json)
