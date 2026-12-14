# P2: independent counterfactual reliability diagnostic

24 preselected exact online prefixes (16 GSM8K, 8 MATH), four independent continuations per feasible action. Conditional independence is in continuation RNG, not prefix or problem identity. No reference outcomes were used to train or select policies.

Greedy selected-value bias: 0.2221, 95% CI [0.0404, 0.4122].
Empirical greedy ranking-error fraction: 0.3750, CI [0.2083, 0.5833]. Finite-reference ranking is not ground truth.
Split-reference top-action stability: 0.8958.

| Group | n | Selected bias | Expected primary Δ accuracy (pp), CI | Δ tokens, CI | Δ utility, CI |
|---|---:|---:|---|---|---|
| all | 24 | 0.2221 | 0.04 [-0.76, 0.99] | 56.09 [10.88, 89.87] | -0.0051 [-0.0139, 0.0047] |
| dataset:gsm8k | 16 | 0.1752 | 0.06 [-0.89, 1.29] | 34.99 [-29.94, 81.47] | -0.0028 [-0.0138, 0.0096] |
| dataset:math500 | 8 | 0.3158 | -0.02 [-1.52, 1.46] | 98.29 [79.11, 121.23] | -0.0098 [-0.0239, 0.0047] |
| q_margin:low | 6 | 0.2884 | 0.03 [-1.78, 1.99] | 32.01 [-96.29, 100.07] | -0.0028 [-0.0215, 0.0158] |
| q_margin:high | 18 | 0.2000 | 0.04 [-0.82, 1.14] | 64.12 [18.94, 93.86] | -0.0059 [-0.0156, 0.0054] |
| top_two_gap_head_std:low | 15 | 0.1939 | -0.01 [-0.79, 0.73] | 62.70 [7.53, 97.94] | -0.0063 [-0.0144, 0.0016] |
| top_two_gap_head_std:high | 9 | 0.2690 | 0.12 [-1.60, 2.27] | 45.08 [-36.08, 94.13] | -0.0032 [-0.0215, 0.0182] |
| head_greedy_disagreement:low | 14 | 0.2758 | 0.51 [-0.64, 1.97] | 60.31 [4.86, 95.82] | -0.0008 [-0.0132, 0.0139] |
| head_greedy_disagreement:high | 10 | 0.1469 | -0.63 [-1.58, 0.10] | 50.19 [-30.02, 98.77] | -0.0112 [-0.0226, -0.0007] |
| greedy_action:CONTINUE | 1 | -0.3593 | -0.69 [-0.69, -0.69] | -285.94 [-285.94, -285.94] | 0.0210 [0.0210, 0.0210] |
| greedy_action:STOP | 22 | 0.2150 | 0.07 [-0.83, 1.10] | 85.65 [74.96, 97.42] | -0.0077 [-0.0165, 0.0027] |
| greedy_action:VERIFY | 1 | 0.9582 | 0.00 [0.00, 0.00] | -252.20 [-252.20, -252.20] | 0.0246 [0.0246, 0.0246] |

Expected values integrate the fixed policy probabilities over independent action draws; they are not additional online episodes. Hierarchical paired-repeat sensitivity intervals are in summary.json.

## Cheap-prior controls and decomposition

| Supplementary independent-reference contrast | Δ accuracy (pp), CI | Δ tokens, CI | Δ utility, CI |
|---|---|---|---|
| reference_c2__vs__greedy | 0.04 [-0.76, 0.99] | 56.09 [10.88, 89.87] | -0.0051 [-0.0139, 0.0047] |
| training_prior_only__vs__greedy | 0.00 [-0.99, 1.13] | 66.55 [10.13, 108.04] | -0.0065 [-0.0175, 0.0055] |
| always_stop__vs__greedy | 0.00 [0.00, 0.00] | -36.57 [-94.57, 0.00] | 0.0036 [0.0000, 0.0092] |
| reference_c2__vs__training_prior_only | 0.04 [-0.16, 0.24] | -10.46 [-19.71, 4.12] | 0.0014 [-0.0010, 0.0039] |
| reference_c2__vs__always_stop | 0.04 [-0.76, 0.99] | 92.67 [77.89, 111.62] | -0.0087 [-0.0169, 0.0009] |
| reference_mode__vs__greedy | 0.00 [0.00, 0.00] | -36.57 [-94.57, 0.00] | 0.0036 [0.0000, 0.0092] |
| reference_c2__vs__reference_mode | 0.04 [-0.76, 0.99] | 92.67 [77.89, 111.62] | -0.0087 [-0.0169, 0.0009] |
| bootstrap_thompson__vs__greedy | -0.21 [-2.08, 1.67] | 67.57 [25.29, 114.50] | -0.0087 [-0.0275, 0.0075] |
| reference_c2__vs__bootstrap_thompson | 0.24 [-1.63, 2.16] | -11.48 [-61.21, 37.17] | 0.0036 [-0.0148, 0.0235] |

Reference-policy utility gain = relative error correction (0.0356) − predicted-value sacrifice (0.0407).
This identity is descriptive; selected-action optimism alone cannot establish a causal benefit of randomness. Prior-only, always-STOP, deterministic-mode and bootstrap Thompson controls were defined after collection began, before reference outcomes were analyzed, and are supplementary.
Empirical maximum regret is upward biased by four-repeat noise. The disjoint two-repeat selection / two-repeat evaluation and stability are saved per state; they do not create a noiseless oracle.
Subgroup thresholds came from the original validation states. Bins can have task and difficulty confounding, small counts and wide intervals. Head disagreement is not calibrated posterior uncertainty.
Single-question subgroup problem-bootstrap intervals are degenerate and do not measure population precision. Likewise, the [0, 0] accuracy contrast for STOP versus greedy reflects identical observed outcomes, not proof of equivalence or zero uncertainty.
No conclusion about sequential exploration, state-distribution shift, a temperature scaling law or joint training cost follows from one checkpoint and one budget.
Acquisition: 296 independent action rollouts, 186057 generated tokens, 2180.92 seconds.
Raw evidence: `outputs/stochastic-vast-v1/retrieved/outputs/stochastic-reference-v1`.
