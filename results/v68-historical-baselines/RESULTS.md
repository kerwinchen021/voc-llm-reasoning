# Nine paired methods on MATH-500

50 previously evaluated MATH-500 questions · outer seeds 103303 and 103307 · 100 matched attempts per method. SC and ESC use two disjoint four-sample pools per question.

Frozen Qwen3-0.6B · Apple M5 · MPS FP16. The 50 previously evaluated questions have two paired outer seeds each. The four older policies reuse their archived measurements. HALT and answer convergence share a synchronized generation clock and charge every probe they consume, including the joint observer time. SC and ESC sum measured sequential times and tokens of their consumed samples and exclude vote replay time. These are full-configuration comparisons with different budgets. Each paired 95% interval uses frozen v68 as its comparator.

| Method | Correct / attempts | Accuracy | Generated tokens / solve | Input + generated tokens / solve | Seconds / solve | Missing final answers | Invalid grades (incl. missing) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v68 · token-first | 47/100 | 47.0% | 395.65 | 673.93 | 8.388 | 4 | 4 |
| Full 512 · no early exit | 49/100 | 49.0% | 461.34 | 739.06 | 9.508 | 4 | 4 |
| DEER · λ = 0.95 | 52/100 | 52.0% | 776.34 | 3,081.31 | 22.065 | 1 | 1 |
| Dynasor-CoT · I = 64, k = 3 | 23/100 | 23.0% | 313.07 | 1,917.63 | 8.772 | 0 | 0 |
| HALT-CoT · θ = 0.02 | 52/100 | 52.0% | 831.93 | 10,117.86 | 25.188 | 1 | 1 |
| Answer convergence · k = 10 | 45/100 | 45.0% | 872.23 | 9,550.02 | 26.175 | 0 | 0 |
| NoThinking · one sample | 45/100 | 45.0% | 365.12 | 479.72 | 9.306 | 37 | 37 |
| Self-consistency · four samples | 65/100 | 65.0% | 5,303.14 | 9,898.60 | 130.137 | 19 | 19 |
| Early-stopping self-consistency · w = 2 | 65/100 | 65.0% | 4,284.31 | 7,982.87 | 104.606 | 19 | 19 |

## Paired estimates against frozen v68 token-first

The difference in accuracy is candidate minus v68, in percentage points. Positive cost savings indicate a cheaper candidate. Brackets give a 95% paired percentile interval from 2,000 question bootstraps with both seeds kept together.

| Method | Accuracy difference (pp) | Generated tokens saved (%) | Input + generated tokens saved (%) | Wall time saved (%) |
| --- | ---: | ---: | ---: | ---: |
| Full 512 · no early exit | +2.00 [-2.00, +6.00] | -16.60 [-26.47, -8.98] | -9.66 [-14.95, -5.37] | -13.36 [-23.21, -5.56] |
| DEER · λ = 0.95 | +5.00 [-4.00, +14.00] | -96.22 [-118.97, -76.37] | -357.22 [-431.41, -293.37] | -163.06 [-199.60, -131.37] |
| Dynasor-CoT · I = 64, k = 3 | -24.00 [-35.00, -14.00] | +20.87 [+7.24, +33.29] | -184.54 [-241.45, -132.20] | -4.58 [-26.07, +14.30] |
| HALT-CoT · θ = 0.02 | +5.00 [-4.00, +14.00] | -110.27 [-136.91, -87.68] | -1401.32 [-1682.82, -1157.35] | -200.30 [-249.01, -155.63] |
| Answer convergence · k = 10 | -2.00 [-12.00, +8.00] | -120.45 [-148.53, -97.48] | -1317.06 [-1487.79, -1156.79] | -212.07 [-262.52, -167.45] |
| NoThinking · one sample | -2.00 [-11.00, +8.00] | +7.72 [-1.33, +15.78] | +28.82 [+23.97, +33.01] | -10.95 [-25.81, +1.52] |
| Self-consistency · four samples | +18.00 [+8.00, +29.00] | -1240.36 [-1362.19, -1143.74] | -1368.79 [-1462.06, -1285.41] | -1451.54 [-1664.80, -1268.91] |
| Early-stopping self-consistency · w = 2 | +18.00 [+8.00, +29.00] | -982.85 [-1104.49, -880.25] | -1084.53 [-1187.64, -989.98] | -1147.16 [-1325.27, -994.12] |

## Probe accounting

| Method | Probes / solve | Generated probe tokens / solve | Triggered stops |
| --- | ---: | ---: | ---: |
| DEER · λ = 0.95 | 2.96 | 12.86 | 52/100 |
| Dynasor-CoT · I = 64, k = 3 | 4.54 | 22.51 | 100/100 |
| HALT-CoT · θ = 0.02 | 14.51 | 70.10 | 48/100 |
| Answer convergence · k = 10 | 14.17 | 67.62 | 43/100 |

## Methods and sampling

The new paragraph policies share a 1,024-token native trace and up to 24 greedy tokens per probe. The five added methods sample applicable native and full-answer stages with temperature 0.6, top-p 0.95 and top-k 20. Local full answers end at a completed nonempty free-response box, EOS or the 512-token cap. The two local voting pools use seeds (103303, 103311, 103313, 103317) and (103307, 103319, 103321, 103323). Ties use the first observed prediction. Missing extractions do not vote and count as misses when every consumed sample is missing.

- **v68 · token-first.** Frozen v68 token-first head (λ = 0.4). Up to 64 native thinking tokens and 512 answer-stage tokens. Archived measurement.
- **Full 512 · no early exit.** Same two-stage pipeline with early stopping disabled. Archived measurement.
- **DEER · λ = 0.95.** Local online DEER adaptation for open-ended MATH-500. Hesitation-triggered trial answers use the λ = 0.95 confidence gate. Up to 1,024 native reasoning tokens. [Method source](https://github.com/iie-ycx/DEER)
- **Dynasor-CoT · I = 64, k = 3.** Local online Dynasor-CoT adaptation for open-ended MATH-500. Probe every 64 native tokens and stop on three consecutive matching nonempty answers. Up to 1,024 native reasoning tokens. [Method source](https://proceedings.neurips.cc/paper_files/paper/2025/hash/d037fd021c9aace128b8ce25001cdb6c-Abstract-Conference.html)
- **HALT-CoT · θ = 0.02.** Team adaptation on open-ended answers. Stop at a paragraph checkpoint if the probe produces an answer and the entropy of its first answer token is below 0.02 nats. The team chose this threshold on its development split. [Method source](https://openreview.net/forum?id=CX5c7C1CZa)
- **Answer convergence · k = 10.** Stop on ten consecutive identical nonempty answers from greedy paragraph probes. [Method source](https://aclanthology.org/2025.emnlp-main.904/)
- **NoThinking · one sample.** Prefill the close-thinking cue and sample one answer of up to 512 tokens. The prompted cue is charged as input. [Method source](https://arxiv.org/abs/2504.09858)
- **Self-consistency · four samples.** Vote over four native samples in fixed seed order. Each sample has separate thinking and answer stages capped at 1,024 and 512 tokens. [Method source](https://arxiv.org/abs/2203.11171) 0 decisions used two samples and 100 used four. Times are sums of sequentially measured component times, excluding vote replay.
- **Early-stopping self-consistency · w = 2.** Test disjoint two-sample windows. Stop after two if both answers agree and are nonempty. Otherwise use four. Vote across every consumed sample. [Method source](https://arxiv.org/abs/2401.10480) 45 decisions used two samples and 55 used four. Times are sums of sequentially measured component times, excluding vote replay.

[Protocol](PROTOCOL.md) · [Paired attempts](report/per_attempt.csv) · [Scorer summary](report/summary.json) · [Integrity audit](audit.json) · [Separate RTX 4090 evidence](https://github.com/kerwinchen021/voc-llm-reasoning/blob/c80920308ffbae6075c45530bca4c86f3504eb36/runs/2026-11-21-mmlupro-485-m5-pro/ext-baselines-a/analysis/EXT_A_RESULTS.md)
