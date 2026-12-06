# Replication of learned versus random stopping on MATH-500

The replication covers the remaining 123 eligible questions. All three policies used the same frozen Qwen3-0.6B checkpoint, a 512-token answer limit, and two paired inference seeds. The development-derived random policy assigned 29 early-stop schedules per seed before inference. Actual end-to-end time includes controller overhead.

| Policy | Correct / attempts | Accuracy | Generated tokens / attempt | Input + generated / attempt | Wall s / attempt | Controller s / attempt |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v68 token-first | 102/246 | 41.46% | 393.64 | 667.76 | 10.533 | 0.2996 |
| Random stopping | 101/246 | 41.06% | 400.80 | 675.31 | 10.246 | 0.0000 |
| Full 512-token policy | 112/246 | 45.53% | 464.53 | 738.23 | 12.038 | 0.0000 |

## Independent replication

The policies met the cost tolerance and the paired accuracy interval included zero. A learned-stopping advantage remains uncertain.

| Paired quantity | Estimate [95% interval] |
| --- | ---: |
| v68 minus random accuracy (percentage points) | +0.41 [-3.66, +4.47] |
| v68 minus random generated tokens | -7.16 [-36.19, +20.50] |
| Random minus v68 tokens (% of v68) | +1.82 [-5.03, +9.62] |
| v68 minus random wall seconds | +0.29 [-0.58, +1.12] |

Only v68 was correct on 11 paired attempts, only random on 10, both on 91, and neither on 134. The primary claim requires an observed random/v68 token ratio between 0.95 and 1.05 inclusive and a strictly positive lower paired accuracy bound. Each of 20,000 bootstrap draws resamples 123 questions with both seeds and all three policies together.

## Secondary comparisons with early exit disabled

| Policy minus full 512 | Accuracy difference, pp [95% interval] | Generated-token difference [95% interval] | Wall-time difference, s [95% interval] |
| --- | ---: | ---: | ---: |
| v68 token-first | -4.07 [-7.32, -1.22] | -70.89 [-96.46, -47.37] | -1.51 [-2.26, -0.81] |
| Random stopping | -4.47 [-8.13, -1.22] | -63.73 [-82.23, -46.41] | -1.79 [-2.34, -1.27] |

| Policy | Actual STOPs | Correct only when stopped | Correct only when continued | Both correct | Both wrong |
| --- | ---: | ---: | ---: | ---: | ---: |
| v68 token-first | 53 | 1 | 11 | 0 | 41 |
| Random stopping | 53 | 2 | 13 | 6 | 32 |

Each actual STOP is compared with the full-512 run on that same question and seed. A natural finish can preempt a scheduled random STOP.

## Two-cohort descriptive summary

The decision to replicate followed inspection of the first 100 questions. These totals describe both cohorts together across 223 distinct questions and 446 attempts per policy. The primary inference above uses the 123 replication questions alone.

| Policy | Correct / attempts | Accuracy | Generated tokens / attempt |
| --- | ---: | ---: | ---: |
| v68 token-first | 183/446 | 41.03% | 397.72 |
| Random stopping | 176/446 | 39.46% | 408.87 |
| Full 512-token policy | 203/446 | 45.52% | 471.63 |

[Replication protocol](../PROTOCOL.md) · [Test assignments](plan.json) · [Per-attempt results](report/per_attempt.csv) · [Comparison data](comparison.json) · [First 100-question report](../../v68-randomized-stopping/test/RESULTS.md)
