# Does v68 choose useful stopping points?

Each of 100 new MATH-500 questions was run with two paired seeds on three frozen policies. All policies could use 512 answer tokens. Random stopping assigned development-derived depths before inference, independently of the question text and generated state.

| Policy | Correct / attempts | Accuracy | Generated tokens / attempt | Input + generated tokens / attempt | Wall s / attempt | Controller s / attempt |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v68 token-first | 81/200 | 40.5% | 402.74 | 694.84 | 10.976 | 0.3343 |
| Random stopping | 75/200 | 37.5% | 418.81 | 711.23 | 11.148 | 0.0000 |
| Full 512-token policy | 91/200 | 45.5% | 480.37 | 772.07 | 12.665 | 0.0000 |

## Primary paired result

| Difference | Estimate [95% interval] |
| --- | ---: |
| v68 minus random accuracy (percentage points) | +3.00 [-1.00, +7.50] |
| v68 minus random generated tokens per attempt | -16.07 [-48.30, +15.26] |
| Random minus v68 generated tokens (% of v68) | +3.99 [-3.66, +12.59] |
| v68 minus random wall seconds per attempt | -0.17 [-1.09, +0.70] |

Only v68 was correct on 11 paired attempts and only random stopping on 5. Both were correct on 70 and both missed on 114.

The two policies met the cost tolerance. The paired accuracy interval includes zero, so the observed difference is inconclusive.

The cost gate uses the observed ratio of mean generated tokens (random divided by v68) from 0.95 through 1.05. All intervals resample 100 whole questions 20,000 times, retaining both seeds and all policies. End-to-end wall time includes policy overhead on mps/float16.

## Secondary comparison with early exit disabled

| Policy minus full 512 | Accuracy difference, pp [95% interval] | Generated-token difference per attempt [95% interval] | Wall seconds difference per attempt [95% interval] |
| --- | ---: | ---: | ---: |
| v68 token-first | -5.00 [-8.50, -2.00] | -77.63 [-106.09, -51.80] | -1.69 [-2.51, -0.94] |
| Random stopping | -8.00 [-12.50, -4.00] | -61.56 [-83.29, -41.59] | -1.52 [-2.15, -0.92] |

## What happened on attempts that stopped?

| Policy | Stops assigned in advance | Active STOPs | Mean / median STOP depth | Correct only with STOP | Correct only with full 512 | Tied |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v68 token-first | — | 44 | 118.3 / 64.5 | 0 | 10 | 34 |
| Random stopping | 46 | 40 | 106.9 / 62.0 | 0 | 16 | 24 |

The STOP table groups each policy's actual interventions and compares each with its own paired full-budget answer. Natural completion before a scheduled depth prevents that STOP. Subgroup counts describe these observed attempts. The primary conclusion concerns the two frozen policies under this random schedule, question sample and inference setup.

[Protocol](../PROTOCOL.md) · [Development calibration](../dev/calibration.json) · [Frozen test schedule](plan.json) · [Per-attempt scores](report/per_attempt.csv) · [Machine-readable analysis](comparison.json)
