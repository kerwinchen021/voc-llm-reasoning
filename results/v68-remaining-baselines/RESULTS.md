# Seventeen paired MATH-500 configurations

Retrospective comparison on the original 50 MATH-500 holdout questions. Seeds 103303 and 103307 give 100 matched attempts per configuration. Nine policies reuse previously verified runs.

Qwen3-0.6B · Apple M5 · MPS FP16. All cost and accuracy intervals compare a method with frozen v68 token-first. The new configurations use synchronized online elapsed time. Historical HALT-CoT and answer-convergence timings include their shared observer. SC and ESC sum the measured times of the samples they consume, excluding vote replay. The local MATH-500 configurations and budgets are specified for each method.

The comparison includes v68, Full 512, and local implementations of fifteen external method families. Each configuration below documents its relationship to its source.

## Accuracy and inference costs

Methods are sorted by observed accuracy, then by generated tokens per solve.

| Method | Correct / attempts | Accuracy | Generated tokens / solve | Input + generated tokens / solve | Seconds / solve | Missing answers | Invalid grades (incl. missing) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Early-stopping self-consistency · w = 2 | 65/100 | 65.0% | 4,284.31 | 7,982.87 | 104.606 | 19 | 19 |
| Self-consistency · four samples | 65/100 | 65.0% | 5,303.14 | 9,898.60 | 130.137 | 19 | 19 |
| CoDE-Stop · team paper-default setting | 52/100 | 52.0% | 751.49 | 2,890.45 | 18.390 | 1 | 1 |
| DEER · λ = 0.95 | 52/100 | 52.0% | 776.34 | 3,081.31 | 22.065 | 1 | 1 |
| HALT-CoT · θ = 0.02 | 52/100 | 52.0% | 831.93 | 10,117.86 | 25.188 | 1 | 1 |
| Full 512 · no early exit | 49/100 | 49.0% | 461.34 | 739.06 | 9.508 | 4 | 4 |
| Thought Calibration · MATH development refit | 49/100 | 49.0% | 461.34 | 1,047.25 | 10.848 | 4 | 4 |
| v68 · token-first | 47/100 | 47.0% | 395.65 | 673.93 | 8.388 | 4 | 4 |
| ThinkBrake · native 512 | 47/100 | 47.0% | 878.55 | 1,599.63 | 19.829 | 38 | 38 |
| NoThinking · one sample | 45/100 | 45.0% | 365.12 | 479.72 | 9.306 | 37 | 37 |
| LYNX · MATH development refit | 45/100 | 45.0% | 443.25 | 1,250.13 | 10.598 | 4 | 4 |
| Answer convergence · k = 10 | 45/100 | 45.0% | 872.23 | 9,550.02 | 26.175 | 0 | 0 |
| OS-Pruner · MATH development refit | 40/100 | 40.0% | 379.18 | 1,096.59 | 8.692 | 5 | 5 |
| TERMINATOR · MATH development refit | 38/100 | 38.0% | 382.03 | 1,103.82 | 9.098 | 5 | 5 |
| BELT · MATH development refit | 24/100 | 24.0% | 156.62 | 646.13 | 3.499 | 4 | 4 |
| Dynasor-CoT · I = 64, k = 3 | 23/100 | 23.0% | 313.07 | 1,917.63 | 8.772 | 0 | 0 |
| s1 · 320-token thinking budget | 20/100 | 20.0% | 324.09 | 861.29 | 7.536 | 0 | 0 |

## Paired differences relative to v68 token-first

Accuracy is the candidate minus v68 in percentage points. Positive savings mean the candidate used fewer resources. Brackets are paired 95% percentile intervals from 2,000 question-level resamples with both seeds retained. Each interval describes its individual comparison. Gains and losses count discordant attempts.

| Method | Accuracy difference (pp) | Generated tokens saved (%) | Input + generated tokens saved (%) | Wall time saved (%) | Gained / lost correct attempts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full 512 · no early exit | +2.00 [-2.00, +6.00] | -16.60 [-26.47, -8.98] | -9.66 [-14.95, -5.37] | -13.36 [-23.21, -5.56] | 3 / 1 |
| DEER · λ = 0.95 | +5.00 [-4.00, +14.00] | -96.22 [-118.97, -76.37] | -357.22 [-431.41, -293.37] | -163.06 [-199.60, -131.37] | 13 / 8 |
| Dynasor-CoT · I = 64, k = 3 | -24.00 [-35.00, -14.00] | +20.87 [+7.24, +33.29] | -184.54 [-241.45, -132.20] | -4.58 [-26.07, +14.30] | 2 / 26 |
| HALT-CoT · θ = 0.02 | +5.00 [-4.00, +14.00] | -110.27 [-136.91, -87.68] | -1401.32 [-1682.82, -1157.35] | -200.30 [-249.01, -155.63] | 13 / 8 |
| Answer convergence · k = 10 | -2.00 [-12.00, +8.00] | -120.45 [-148.53, -97.48] | -1317.06 [-1487.79, -1156.79] | -212.07 [-262.52, -167.45] | 10 / 12 |
| NoThinking · one sample | -2.00 [-11.00, +8.00] | +7.72 [-1.33, +15.78] | +28.82 [+23.97, +33.01] | -10.95 [-25.81, +1.52] | 7 / 9 |
| Self-consistency · four samples | +18.00 [+8.00, +29.00] | -1240.36 [-1362.19, -1143.74] | -1368.79 [-1462.06, -1285.41] | -1451.54 [-1664.80, -1268.91] | 21 / 3 |
| Early-stopping self-consistency · w = 2 | +18.00 [+8.00, +29.00] | -982.85 [-1104.49, -880.25] | -1084.53 [-1187.64, -989.98] | -1147.16 [-1325.27, -994.12] | 21 / 3 |
| s1 · 320-token thinking budget | -27.00 [-39.00, -16.00] | +18.09 [+9.21, +25.73] | -27.80 [-36.67, -20.11] | +10.15 [-3.01, +20.84] | 1 / 28 |
| CoDE-Stop · team paper-default setting | +5.00 [-4.00, +14.00] | -89.94 [-110.23, -71.20] | -328.89 [-395.79, -268.39] | -119.25 [-148.18, -93.15] | 13 / 8 |
| ThinkBrake · native 512 | +0.00 [-7.00, +7.00] | -122.05 [-142.07, -104.74] | -137.36 [-152.26, -123.85] | -136.40 [-165.06, -112.14] | 6 / 6 |
| LYNX · MATH development refit | -2.00 [-9.00, +4.00] | -12.03 [-22.44, -3.24] | -85.50 [-95.60, -76.24] | -26.36 [-40.45, -13.14] | 3 / 5 |
| TERMINATOR · MATH development refit | -9.00 [-19.00, +0.00] | +3.44 [-6.88, +11.96] | -63.79 [-73.26, -54.70] | -8.48 [-22.63, +3.76] | 4 / 13 |
| Thought Calibration · MATH development refit | +2.00 [-2.00, +6.00] | -16.60 [-26.47, -8.98] | -55.39 [-71.29, -41.08] | -29.33 [-43.07, -16.91] | 3 / 1 |
| BELT · MATH development refit | -23.00 [-34.00, -13.00] | +60.41 [+52.54, +67.64] | +4.13 [-2.77, +10.53] | +58.28 [+48.86, +66.31] | 2 / 25 |
| OS-Pruner · MATH development refit | -7.00 [-17.00, +2.00] | +4.16 [-6.10, +13.20] | -62.72 [-73.75, -51.76] | -3.63 [-19.69, +10.44] | 5 / 12 |

## Configurations

- **v68 · token-first.** Frozen v68 token-first head (λ = 0.4). Up to 64 native thinking tokens and 512 answer-stage tokens. Archived measurement.
- **Full 512 · no early exit.** Same two-stage pipeline with early stopping disabled. Archived measurement.
- **DEER · λ = 0.95.** Local online DEER adaptation for open-ended MATH-500. Hesitation-triggered trial answers use the λ = 0.95 confidence gate. Up to 1,024 native reasoning tokens. [Source](https://github.com/iie-ycx/DEER)
- **Dynasor-CoT · I = 64, k = 3.** Local online Dynasor-CoT adaptation for open-ended MATH-500. Probe every 64 native tokens and stop on three consecutive matching nonempty answers. Up to 1,024 native reasoning tokens. [Source](https://proceedings.neurips.cc/paper_files/paper/2025/hash/d037fd021c9aace128b8ce25001cdb6c-Abstract-Conference.html)
- **HALT-CoT · θ = 0.02.** Team adaptation on open-ended answers. Stop at a paragraph checkpoint if the probe produces an answer and the entropy of its first answer token is below 0.02 nats. The team chose this threshold on its development split. [Source](https://openreview.net/forum?id=CX5c7C1CZa)
- **Answer convergence · k = 10.** Stop on ten consecutive identical nonempty answers from greedy paragraph probes. [Source](https://aclanthology.org/2025.emnlp-main.904/)
- **NoThinking · one sample.** Prefill the close-thinking cue and sample one answer of up to 512 tokens. The prompted cue is charged as input. [Source](https://arxiv.org/abs/2504.09858)
- **Self-consistency · four samples.** Vote over four native samples in fixed seed order. Each sample has separate thinking and answer stages capped at 1,024 and 512 tokens. [Source](https://arxiv.org/abs/2203.11171)
- **Early-stopping self-consistency · w = 2.** Test disjoint two-sample windows. Stop after two if both answers agree and are nonempty. Otherwise use four. Vote across every consumed sample. [Source](https://arxiv.org/abs/2401.10480)
- **s1 · 320-token thinking budget.** Team upper-bound intervention transferred to open-ended MATH on Qwen3-0.6B. No s1-32B weights or lower-budget extension. Team budget-forcing upper bound on frozen Qwen3-0.6B. Sample up to 320 native thinking tokens, then generate one greedy boxed readout of up to 24 tokens. The team's development table selected B=320. [Source](https://github.com/kerwinchen021/voc-llm-reasoning/blob/c80920308ffbae6075c45530bca4c86f3504eb36/runs/2026-11-21-mmlupro-485-m5-pro/ext-baselines-a/analysis/eval_external.py) [Paper](https://arxiv.org/abs/2501.19393)
- **CoDE-Stop · team paper-default setting.** Team stopping rules ported to online open-ended MATH; includes sampled hesitation lookahead, unsuccessful probes and the final readout. Native thinking up to 1,024 tokens. Inspect hesitation checkpoints using greedy boxed probes of up to 24 tokens. Stop at mean token probability 0.95 on the first checkpoint, 0.90 subsequently, or cumulative degeneration score 9.5 with low-confidence cutoff 0.55. [Source](https://github.com/kerwinchen021/voc-llm-reasoning/blob/c80920308ffbae6075c45530bca4c86f3504eb36/runs/2026-11-21-mmlupro-485-m5-pro/ext-baselines-a/analysis/eval_external.py) [Paper](https://arxiv.org/abs/2604.04930)
- **ThinkBrake · native 512.** Local native 512-token configuration. ASCII sentence punctuation and final line breaks mark boundaries; the answer stops on a completed MATH box. Team native 512 configuration on frozen Qwen3. At a sentence or line end, close thinking when the temperature-scaled logit margin of the best continuation over the closing token is at most 0.1. Sample up to 512 reasoning tokens at T=0.6 and write up to 512 greedy answer tokens. [Source](https://aclanthology.org/2026.findings-acl.1095/)
- **LYNX · MATH development refit.** Local refit of the team's v60 answer-stream adaptation on 16 MATH development questions, with 8 separate questions for calibration and two seeds each. Uses Qwen3-0.6B, 64 sampled thinking tokens, up to 512 greedy answer tokens and 134 causal features. A forced answer includes a fresh prefix prefill and up to 16 boxed readout tokens. At newline boundaries, threshold a logistic probe for correctness of a forced answer. Select the threshold on separate calibration questions with empirical degradation limit 5% among correct full answers. Frozen decision threshold: 0.85. The frozen head used 16 development questions for fitting and 8 separate questions for calibration. Its stopping threshold is 0.85. [Source](https://arxiv.org/abs/2512.05325)
- **TERMINATOR · MATH development refit.** Local refit of the team's v60 answer-stream adaptation on 16 MATH development questions, with 8 separate questions for calibration and two seeds each. Uses Qwen3-0.6B, 64 sampled thinking tokens, up to 512 greedy answer tokens and 134 causal features. A forced answer includes a fresh prefix prefill and up to 16 boxed readout tokens. Check each answer position. Stop when a logistic probe for prior appearance of the eventual answer in the generated text reaches 0.90. Frozen decision threshold: 0.9. The frozen head used 16 development questions for fitting and 8 separate questions for calibration. Its stopping threshold is 0.9. [Source](https://arxiv.org/abs/2603.12529)
- **Thought Calibration · MATH development refit.** Local refit of the team's v60 answer-stream adaptation on 16 MATH development questions, with 8 separate questions for calibration and two seeds each. Uses Qwen3-0.6B, 64 sampled thinking tokens, up to 512 greedy answer tokens and 134 causal features. A forced answer includes a fresh prefix prefill and up to 16 boxed readout tokens. Check each position for agreement between a forced boxed answer and the terminal answer. Select the threshold with up to 10% empirical disagreement over development calibration attempts. Frozen decision threshold: 1.01. The frozen head used 16 development questions for fitting and 8 separate questions for calibration. Its stopping threshold is 1.01. [Source](https://aclanthology.org/2025.emnlp-main.722/)
- **BELT · MATH development refit.** Local refit of the team's v60 answer-stream adaptation on 16 MATH development questions, with 8 separate questions for calibration and two seeds each. Uses Qwen3-0.6B, 64 sampled thinking tokens, up to 512 greedy answer tokens and 134 causal features. A forced answer includes a fresh prefix prefill and up to 16 boxed readout tokens. Every 16 answer tokens, compare predicted correctness now and at the end, charging predicted remaining tokens at price 0.20 per 1,024 tokens. Frozen decision threshold: 0. The frozen head used 16 development questions for fitting and 8 separate questions for calibration. Its stopping threshold is 0. [Source](https://arxiv.org/abs/2610.30450)
- **OS-Pruner · MATH development refit.** Local refit of the team's v60 answer-stream adaptation on 16 MATH development questions, with 8 separate questions for calibration and two seeds each. Uses Qwen3-0.6B, 64 sampled thinking tokens, up to 512 greedy answer tokens and 134 causal features. A forced answer includes a fresh prefix prefill and up to 16 boxed readout tokens. At newline boundaries, compare forced-answer success with fitted continuation values. Use eight iterations of fitted Q evaluation and price 0.80 per 1,024 tokens. Frozen decision threshold: 0. The frozen head used 16 development questions for fitting and 8 separate questions for calibration. Its stopping threshold is 0. [Source](https://arxiv.org/abs/2607.11089)

[Frozen method descriptors](methods.json) · [Scored attempts](report/per_attempt.csv) · [Paired estimates](report/summary.json) · [Integrity audit](audit.json) · [Previous nine-method results](../v68-historical-baselines/RESULTS.md)
