# MATH-500 development fit for the five answer-stream policies

The fit used 16 questions and 32 question–seed pairs. Threshold calibration used 8 separate questions and 16 pairs. Both splits used seeds 103303 and 103307 and excluded the 50 formal questions.

The training bank contains 11,556 causal states and 1,109 actually generated forced exits. Calibration required 102 further forced exits.

Training probed every 16 answer tokens and up to 12 additional newline positions spread over each trace. Each forced answer and the full answer were graded against the pinned development gold with Math-Verify. TERMINATOR uses labels from the appearance of the eventual answer in the preceding text.

| Policy | Empirical risk target | Harmful outcomes / denominator | Selected threshold | Calibration exits |
| --- | ---: | ---: | ---: | ---: |
| lynx | 0.05 | 0 / 7 | 0.85 | 7 |
| thought_calibration | 0.10 | 0 / 16 | 1.01 | 0 |

LYNX counts correct full answers changed to wrong among full-correct attempts. Thought Calibration counts changed or invalid forced answers among all calibration attempts. Both risk figures describe this small calibration set. A threshold of 1.01 disables early exits. TERMINATOR uses 0.90, BELT uses a token price of 0.20 per 1,024 tokens, and OS-Pruner uses 0.80.

These are locally trained Qwen3-0.6B adaptations. The team's December 4 RTX results are separate experiments. The JSON weights and receipt link each measurement to its trace, code, dataset and question split.

Frozen model SHA-256: `f109d57b1ac9f1e17ade4d9de9d1c59e29fb1bf97e6e5afcc86aaef1fcfcd430`.
