# The remaining eight external method families on MATH-500

This retrospective study uses the original ordered 50 MATH-500 questions, two paired outer seeds (103303 and 103307), the frozen Qwen3-0.6B checkpoint, and the same Apple M5 FP16 and Math-Verify environment as the previous nine-method comparison. One configuration represents each new family. The team development leaderboard covers MMLU-Pro and TabMWP; all added scores here are computed from local MATH-500 inference.

| Family | Prespecified local setting |
| --- | --- |
| s1 | Team's 320-token upper thinking budget, followed by a short forced answer. |
| CoDE-Stop | Team paper-default hesitation-based confidence and degeneration gates, with the complete cost of each trial answer. |
| ThinkBrake | Team native 512-token reasoning and 512-token answer setting. Stop gate at sentence boundaries with temperature-scaled margin 0.1. |
| LYNX | A newline probe for the correctness of an immediate answer. Select its threshold with a 5% empirical loss limit among correct full answers on the calibration split. |
| TERMINATOR | A per-token probe for prior occurrence of the eventual answer in the text. Frozen threshold 0.90. |
| Thought Calibration | A per-token probe for agreement with the full answer. Select its threshold with a 10% empirical disagreement limit on calibration questions. |
| BELT | Estimate current correctness, terminal correctness and remaining length. Check every 16 answer tokens at price 0.20 per 1,024 tokens. |
| OS-Pruner | At newlines compare the estimated value of stopping with the fitted value of continuing to the next checkpoint. The token price is 0.80 per 1,024 tokens. |

The last five settings are local refits inspired by the team’s adaptations. They use 134 causal features from the sampled 64-token reasoning stage and greedy answer stream. Forced answers use up to 16 readout tokens. The existing 24 development questions from the fixed-budget study give 16 fitting and eight calibration questions, separated by problem ID and disjoint from all 50 evaluation questions. Each has two seeds. Empirical calibration here describes these development cases. The exact weights and selected thresholds are frozen before the five methods run on the evaluation questions.

The new configurations run one at a time, with synchronized end-to-end wall time. Generated-token costs include sampled thinking, emitted answer tokens and forced readouts as counted by the relevant runner. Input counts include repeated prefills. A missing answer counts as incorrect. Accuracy and cost differences versus frozen v68 are paired by question and seed, with 2,000 bootstrap samples drawn by question. Distinct budgets yield a comparison of complete systems. The archived nine-method comparisons retain their original timing conventions.

[Team leaderboard](https://jiangpf2022.github.io/research-station/app/assets/voc/replays/leaderboard/index.html) · [Frozen local settings](methods.json) · [Nine-method archive](../v68-historical-baselines/RESULTS.md)
