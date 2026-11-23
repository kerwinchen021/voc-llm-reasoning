# Evidence-aware answer recovery across two benchmarks

128 development groups and two seeds. Chosen recipe uses greedy decoding with the existing short repair before an independent rerun.
The selected deployment uses the frozen reasoner and controller. The development screen also tests restarting before the short repair, using a fresh seed and a 256-token native plus 256-token answer cap.
The project exposure audit leaves insufficient GSM8K groups under the existing selection protocol. The second cohort is drawn from AllArith after excluding normalized and number-masked aliases of prior corpora. The previously sealed GSM8K panel stays sealed.

| Dataset | Policy | Accuracy | Complete generated tokens | Measured seconds |
| --- | --- | ---: | ---: | ---: |
| ASDiv | Original70 | 81.77% | 518.83 | 3.212 |
| ASDiv | Fixed short path (v58) | 79.17% | 261.81 | 1.688 |
| ASDiv | Greedy with answer recovery | 84.38% | 261.91 | 1.890 |
| AllArith | Original70 | 87.50% | 438.04 | 2.293 |
| AllArith | Fixed short path (v58) | 88.67% | 194.39 | 0.918 |
| AllArith | Greedy with answer recovery | 89.06% | 198.84 | 0.880 |
| combined | Original70 | 85.04% | 472.66 | 2.687 |
| combined | Fixed short path (v58) | 84.60% | 223.29 | 1.248 |
| combined | Greedy with answer recovery | 87.05% | 225.87 | 1.313 |

ASDiv accuracy change +2.60 points [-1.04, +6.25] against Original70, with 49.52% token savings [+44.84, +53.71] and 41.14% less measured wall time.

AllArith accuracy change +1.56 points [-1.56, +5.08] against Original70, with 54.61% token savings [+51.85, +57.19] and 61.61% less measured wall time.

combined accuracy change +2.01 points [-0.45, +4.46] against Original70, with 52.21% token savings [+49.48, +54.70] and 51.12% less measured wall time.

## Cost forecast evaluated before decoding and after 64 tokens

| Dataset | Observed tokens | Question-only WAPE | Checkpoint WAPE | Difference in WAPE (95% interval) |
| --- | ---: | ---: | ---: | ---: |
| combined | 225.87 | 30.10% | 29.52% | -0.58 pp [-1.28, +0.10] |
| ASDiv | 261.91 | 28.60% | 27.44% | -1.16 pp [-2.03, -0.35] |
| AllArith | 198.84 | 31.58% | 31.57% | 0.00 pp [-1.11, +1.08] |

## Decode routing on archived paired trajectories

This secondary rule chooses a decode mode from the shared 64-token prefix. Generated costs come from the executed paths. The reporting protocol leaves batch wall time for a new online run.
The frozen rule selects the sampled decoder on 279 of 448 states.

| Control | Paired accuracy change (95% interval) | Generated-token savings |
| --- | ---: | ---: |
| original70 | 0.00 pp [-2.46, +2.68] | 52.63% |
| greedy | -2.01 pp [-3.12, -0.89] | 0.87% |
| v58 | +0.45 pp [-0.89, +1.79] | -0.28% |
| fixed_random_expected | -0.69 pp [-1.58, +0.16] | 0.25% |

- [Held-out audit](../outputs/stochastic-evidence-restart-v24-mixed224-metal/AUDIT.json)
- [Cost and recovery diagnostics](../outputs/stochastic-evidence-restart-v24-mixed224-metal/COST_AUDIT.json)
- [Development screen](../outputs/stochastic-evidence-restart-v24-development-metal/AUDIT.json)
- [Authors’ AllArith data](https://github.com/CogComp/arithmetic/tree/9c8b5855e9d25dc312f25569fccb740cab6ab61e/data)
