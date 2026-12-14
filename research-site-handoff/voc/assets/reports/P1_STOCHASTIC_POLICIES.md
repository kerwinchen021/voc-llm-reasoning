# P1: frozen stochastic policies, fresh paired online evaluation

Qwen3-0.6B; 48 questions (32 GSM8K, 16 MATH-500), three fresh seeds; 144 episodes per policy. No retraining.
The primary policy was selected on historical validation outcomes before this run. All eleven frozen policies are reported.

| Policy | Accuracy (%) | Full tokens / question | Δ accuracy (pp), 95% CI | Token saving (%) | Measured components (s) |
|---|---:|---:|---|---:|---:|
| Greedy | 63.89 | 713.87 | 0.00 [0.00, 0.00] | 0.00 | 8.868 |
| Legacy conservative | 62.50 | 638.04 | -1.39 [-4.17, 1.39] | 10.62 | 7.931 |
| Uniform | 64.58 | 944.58 | 0.69 [-4.17, 5.56] | -32.32 | 11.742 |
| Epsilon-greedy | 65.28 | 776.64 | 1.39 [-1.39, 4.17] | -8.79 | 9.659 |
| Softmax | 63.89 | 956.15 | 0.00 [-4.86, 4.86] | -33.94 | 11.903 |
| Top-3 softmax | 63.89 | 964.50 | 0.00 [-4.86, 4.86] | -35.11 | 12.003 |
| Margin adaptive | 65.28 | 940.56 | 1.39 [-3.47, 6.25] | -31.76 | 11.718 |
| Reference softmax (primary) | 65.28 | 728.37 | 1.39 [-1.39, 4.17] | -2.03 | 9.046 |
| Entropy-matched fixed T | 65.28 | 914.24 | 1.39 [-3.47, 6.25] | -28.07 | 11.351 |
| Top-2 softmax | 66.67 | 867.59 | 2.78 [-2.08, 7.64] | -21.53 | 10.774 |
| Top-4 softmax | 63.89 | 956.15 | 0.00 [-4.86, 4.86] | -33.94 | 11.903 |

Primary token difference: 14.50, 95% CI [-31.61, 58.31]. Component-time saving: -2.00%, CI [-8.59, 4.58]%.

## Dataset-specific primary contrast

| Cohort | Greedy accuracy / tokens | Primary accuracy / tokens | Δ accuracy (pp), 95% CI | Token saving (%) |
|---|---|---|---|---:|
| gsm8k | 70.83% / 561.22 | 71.88% / 561.52 | 1.04 [-2.08, 4.17] | -0.05 |
| math500 | 50.00% / 1019.17 | 52.08% / 1062.06 | 2.08 [0.00, 6.25] | -4.21 |

## Statistical and cost boundary

Paired problem bootstrap retains all three seed repeats. Pointwise intervals are conditional on the realized seed panel and not selection-adjusted. A nonsignificant accuracy difference is not noninferiority. This pilot cannot resolve +0.1 pp.
Timing sums freshly measured prefix execution, selected-action execution, eligibility and controller/sampling; it includes tool and executor overhead. It is not a separately timed service request, FLOPs or energy. The full wall-component sum and all submitted input tokens are also retained.
Acquisition: 461 action forks, 341520 generated tokens, 4252.10 seconds. Unchosen forks are research cost, not deployment cost.
The original cost objective is incremental token utility; no additional token penalty was subtracted at selection.
Exact frozen checkpoint: `5497fb1bdf98d9e0ddae4dce72768b56462b6892344aab084ec60e2d6e672baa`.
Audited policy records: 1584; independently regraded online + reference action outcomes: 757.
Raw evidence: `outputs/stochastic-vast-v1/retrieved/outputs/stochastic-online-v1`. Source hashes are in AUDIT.json and PROVENANCE.json.
