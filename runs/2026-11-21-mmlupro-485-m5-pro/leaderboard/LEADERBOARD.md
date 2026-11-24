# VoC leaderboard (development panels)

Accuracy delta vs Original70 in percentage points and generated-token saving, per panel (MMLU-Pro 477 dev, TabMWP 623 author-train; seeds 103303/103307). Gate per panel: Δ ≥ +0.1 pp and saving ≥ 50%. Development data only: a full row here is a candidate for independent validation, not a gate pass. Regenerate with `python3 make_leaderboard.py`.

| rank | method | gate panels | worst Δpp | mean Δpp | min saving % | CI>0 panels | mmlupro477/103303 | mmlupro477/103307 | tabmwp623/103303 | tabmwp623/103307 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `fixed_a448·same-hw` | 4/4 | +2.10 | +3.23 | 53.5 | 1/4 | +2.31 / 53.5% ✓ | +2.10 / 54.7% ✓ | +3.53 / 55.7% ✓ | +4.98 / 57.9% ✓ |
| 2 | `v60_full·same-hw` | 4/4 | +1.89 | +3.96 | 51.7 | 1/4 | +3.35 / 51.7% ✓ | +1.89 / 52.7% ✓ | +4.49 / 54.6% ✓ | +6.10 / 56.8% ✓ |
| 3 | `fixed_a448` | 4/4 | +0.84 | +2.75 | 54.7 | 1/4 | +3.56 / 55.5% ✓ | +0.84 / 55.6% ✓ | +1.61 / 54.7% ✓ | +4.98 / 57.4% ✓ |
| 4 | `signals_online·same-hw` | 4/4 | +0.84 | +3.54 | 54.2 | 2/4 | +2.73 / 56.1% ✓ | +0.84 / 56.3% ✓ | +4.82 / 54.2% ✓ | +5.78 / 54.2% ✓ |
| 5 | `fixed_a384·same-hw` | 4/4 | +0.63 | +3.21 | 55.6 | 1/4 | +2.73 / 55.6% ✓ | +0.63 / 56.5% ✓ | +3.53 / 57.0% ✓ | +5.94 / 59.1% ✓ |
| 6 | `v60_full` | 4/4 | +0.63 | +3.48 | 53.6 | 2/4 | +4.61 / 53.8% ✓ | +0.63 / 53.6% ✓ | +2.57 / 53.6% ✓ | +6.10 / 56.3% ✓ |
| 7 | `archived·same-hw` | 4/4 | +0.21 | +3.09 | 54.5 | 1/4 | +2.52 / 54.8% ✓ | +0.21 / 55.8% ✓ | +4.01 / 54.5% ✓ | +5.62 / 55.9% ✓ |
| 8 | `archived` | 3/4 | +0.00 | +2.69 | 54.1 | 0/4 | +4.19 / 55.4% ✓ | +0.00 / 54.9% | +2.25 / 54.1% ✓ | +4.33 / 55.8% ✓ |
| 9 | `signals·same-hw` | 3/4 | -0.42 | +2.60 | 55.5 | 1/4 | +1.68 / 55.8% ✓ | -0.42 / 55.6% | +4.33 / 55.5% ✓ | +4.82 / 57.5% ✓ |
| 10 | `fixed_a384` | 3/4 | -0.63 | +2.73 | 56.0 | 1/4 | +3.98 / 57.5% ✓ | -0.63 / 57.4% | +1.61 / 56.0% ✓ | +5.94 / 58.7% ✓ |
| 11 | `signals@50.5` | 3/4 | -1.26 | +1.60 | 50.1 | 0/4 | +2.52 / 50.1% ✓ | -1.26 / 50.9% | +1.12 / 52.5% ✓ | +4.01 / 51.9% ✓ |
| 12 | `signals@52` | 3/4 | -1.47 | +1.67 | 53.5 | 1/4 | +1.89 / 54.1% ✓ | -1.47 / 53.8% | +1.61 / 53.5% ✓ | +4.65 / 53.5% ✓ |
| 13 | `fixed_a320·same-hw` | 2/4 | -1.89 | +1.04 | 58.6 | 1/4 | -0.84 / 58.6% | -1.89 / 59.2% | +1.44 / 58.9% ✓ | +5.46 / 60.9% ✓ |
| 14 | `signals` | 3/4 | -1.89 | +1.71 | 55.2 | 1/4 | +2.31 / 56.4% ✓ | -1.89 / 56.3% | +1.44 / 55.2% ✓ | +4.98 / 56.0% ✓ |
| 15 | `signals_online` | 3/4 | -2.10 | +1.42 | 54.4 | 1/4 | +1.68 / 56.3% ✓ | -2.10 / 55.4% | +1.28 / 54.4% ✓ | +4.82 / 55.2% ✓ |
| 16 | `signals_online@52` | 3/4 | -2.31 | +1.28 | 50.1 | 1/4 | +2.31 / 53.3% ✓ | -2.31 / 51.2% | +0.48 / 50.9% ✓ | +4.65 / 50.1% ✓ |
| 17 | `fixed_a320` | 2/4 | -3.14 | +0.56 | 58.0 | 1/4 | +0.42 / 60.4% ✓ | -3.14 / 60.0% | -0.48 / 58.0% | +5.46 / 60.4% ✓ |
| 18 | `random_matched_to_signals·same-hw` | 1/4 | -7.78 | -2.88 | 55.5 | 0/4 | +0.49 / 55.6% ✓ | -0.40 / 55.5% | -7.78 / 55.5% | -3.83 / 57.4% |
| 19 | `random_matched_to_signals` | 0/4 | -9.27 | -4.06 | 55.2 | 0/4 | -4.11 / 56.5% | -1.66 / 56.3% | -9.27 / 55.2% | -1.20 / 56.0% |
| 20 | `random_matched_to_signals@50.5` | 0/4 | -9.76 | -5.89 | 50.0 | 0/4 | -9.28 / 50.0% | -4.33 / 50.9% | -9.76 / 52.5% | -0.20 / 51.9% |
| 21 | `random_matched_to_signals@52` | 1/4 | -13.82 | -6.46 | 53.6 | 0/4 | -8.56 / 54.2% | -13.82 / 53.8% | +2.57 / 53.6% ✓ | -6.03 / 53.8% |
| 22 | `archived@52` | 3/4 | +0.42 | +2.58 | 49.9 | 0/4 | +3.98 / 52.9% ✓ | +0.42 / 51.9% ✓ | +1.77 / 49.9% | +4.17 / 53.5% ✓ |
| 23 | `archived@50.5` | 3/4 | +0.21 | +2.43 | 48.1 | 0/4 | +3.56 / 51.5% ✓ | +0.21 / 50.7% ✓ | +1.61 / 48.1% | +4.33 / 53.0% ✓ |
| 24 | `signals_online@50.5` | 2/4 | -1.68 | +1.90 | 48.5 | 1/4 | +2.52 / 51.8% ✓ | -1.68 / 51.1% | +1.61 / 50.2% ✓ | +5.14 / 48.5% |

## Methods

- `fixed_a448·same-hw`: v60 stream, stop at answer token 448 and read out the option. Hardware: both RTX 5090. Source: `../v60-signal/analysis/V60_SIGNAL_ANALYSIS_O70_5090.json`.
- `v60_full·same-hw`: v60 bounded cascade, cap 512 (64-token prefix, capped answer, candidate/repair, late option choice). Hardware: both RTX 5090. Source: `../v60-signal/analysis/V60_SIGNAL_ANALYSIS_O70_5090.json`.
- `fixed_a448`: v60 stream, stop at answer token 448 and read out the option. Hardware: v60: RTX 5090; Original70: RTX 5070 Ti. Source: `../v60-signal/analysis/V60_SIGNAL_ANALYSIS.json`.
- `signals_online·same-hw`: same, lambda controlled online per batch of 8 (saving target 55%). Hardware: both RTX 5090. Source: `../v60-signal/analysis/V60_SIGNAL_ANALYSIS_O70_5090.json`.
- `fixed_a384·same-hw`: v60 stream, stop at answer token 384 and read out the option. Hardware: both RTX 5090. Source: `../v60-signal/analysis/V60_SIGNAL_ANALYSIS_O70_5090.json`.
- `v60_full`: v60 bounded cascade, cap 512 (64-token prefix, capped answer, candidate/repair, late option choice). Hardware: v60: RTX 5090; Original70: RTX 5070 Ti. Source: `../v60-signal/analysis/V60_SIGNAL_ANALYSIS.json`.
- `archived·same-hw`: same policy with read-out and position features only (no token signals) (saving target 55%). Hardware: both RTX 5090. Source: `../v60-signal/analysis/V60_SIGNAL_ANALYSIS_O70_5090.json`.
- `archived`: same policy with read-out and position features only (no token signals) (saving target 55%). Hardware: v60: RTX 5090; Original70: RTX 5070 Ti. Source: `../v60-signal/analysis/V60_SIGNAL_ANALYSIS.json`.
- `signals·same-hw`: VoC stop/continue/switch on the v60 stream, token signals, lambda fitted offline (saving target 55%). Hardware: both RTX 5090. Source: `../v60-signal/analysis/V60_SIGNAL_ANALYSIS_O70_5090.json`.
- `fixed_a384`: v60 stream, stop at answer token 384 and read out the option. Hardware: v60: RTX 5090; Original70: RTX 5070 Ti. Source: `../v60-signal/analysis/V60_SIGNAL_ANALYSIS.json`.
- `signals@50.5`: VoC stop/continue/switch on the v60 stream, token signals, lambda fitted offline (saving target 50.5%). Hardware: v60: RTX 5090; Original70: RTX 5070 Ti. Source: `../v60-signal/analysis/V60_SIGNAL_ANALYSIS_T0.505.json`.
- `signals@52`: VoC stop/continue/switch on the v60 stream, token signals, lambda fitted offline (saving target 52%). Hardware: v60: RTX 5090; Original70: RTX 5070 Ti. Source: `../v60-signal/analysis/V60_SIGNAL_ANALYSIS_T0.52.json`.
- `fixed_a320·same-hw`: v60 stream, stop at answer token 320 and read out the option. Hardware: both RTX 5090. Source: `../v60-signal/analysis/V60_SIGNAL_ANALYSIS_O70_5090.json`.
- `signals`: VoC stop/continue/switch on the v60 stream, token signals, lambda fitted offline (saving target 55%). Hardware: v60: RTX 5090; Original70: RTX 5070 Ti. Source: `../v60-signal/analysis/V60_SIGNAL_ANALYSIS.json`.
- `signals_online`: same, lambda controlled online per batch of 8 (saving target 55%). Hardware: v60: RTX 5090; Original70: RTX 5070 Ti. Source: `../v60-signal/analysis/V60_SIGNAL_ANALYSIS.json`.
- `signals_online@52`: same, lambda controlled online per batch of 8 (saving target 52%). Hardware: v60: RTX 5090; Original70: RTX 5070 Ti. Source: `../v60-signal/analysis/V60_SIGNAL_ANALYSIS_T0.52.json`.
- `fixed_a320`: v60 stream, stop at answer token 320 and read out the option. Hardware: v60: RTX 5090; Original70: RTX 5070 Ti. Source: `../v60-signal/analysis/V60_SIGNAL_ANALYSIS.json`.
- `random_matched_to_signals·same-hw`: uninformed random mix of the same actions at the same cost (saving target 55%). Hardware: both RTX 5090. Source: `../v60-signal/analysis/V60_SIGNAL_ANALYSIS_O70_5090.json`.
- `random_matched_to_signals`: uninformed random mix of the same actions at the same cost (saving target 55%). Hardware: v60: RTX 5090; Original70: RTX 5070 Ti. Source: `../v60-signal/analysis/V60_SIGNAL_ANALYSIS.json`.
- `random_matched_to_signals@50.5`: uninformed random mix of the same actions at the same cost (saving target 50.5%). Hardware: v60: RTX 5090; Original70: RTX 5070 Ti. Source: `../v60-signal/analysis/V60_SIGNAL_ANALYSIS_T0.505.json`.
- `random_matched_to_signals@52`: uninformed random mix of the same actions at the same cost (saving target 52%). Hardware: v60: RTX 5090; Original70: RTX 5070 Ti. Source: `../v60-signal/analysis/V60_SIGNAL_ANALYSIS_T0.52.json`.
- `archived@52`: same policy with read-out and position features only (no token signals) (saving target 52%). Hardware: v60: RTX 5090; Original70: RTX 5070 Ti. Source: `../v60-signal/analysis/V60_SIGNAL_ANALYSIS_T0.52.json`.
- `archived@50.5`: same policy with read-out and position features only (no token signals) (saving target 50.5%). Hardware: v60: RTX 5090; Original70: RTX 5070 Ti. Source: `../v60-signal/analysis/V60_SIGNAL_ANALYSIS_T0.505.json`.
- `signals_online@50.5`: same, lambda controlled online per batch of 8 (saving target 50.5%). Hardware: v60: RTX 5090; Original70: RTX 5070 Ti. Source: `../v60-signal/analysis/V60_SIGNAL_ANALYSIS_T0.505.json`.
## 实验矩阵（2026-11-23 17:05，规则事先写定）
32 个变体先在 80% 的选择集上用折外结果比较，选出的赢家再在 20% 的留出集上各评一次，见 `../v60-signal/analysis/matrix/MATRIX_RESULTS.md`。赢家 `D.cont+switch.signals.gbm.t53`（不提前停，只决定继续 v60 还是切换到 Original70）在选择集上最差格 +1.59（v60_full 为 +1.32），但在留出集上只过了 2/4 格，最差 −2.90，没有复现；v60_full 在同一留出集上同样是 2/4，最差 −2.02。每格只有约 100–140 题，95% 区间约为 ±10 pp。目前排在前面的方法都只是候选，单面板的过门结论受抽样噪声影响很大。

## voc-batch-1（2026-11-23 21:10，同硬件，全部题目）
| 变体 | 最差 Δpp | 最低节省 |
|---|---|---|
| `p64_c448` | +2.31 | 53.3% |
| `p64_c512`（v60_full） | +1.89 | 51.7% |
| `p64_c384` | +1.26 | 55.0% |
| `p64_c640` | +4.19 | 49.6%（不合格） |
| `p32_c512` | −0.21 | 54.3% |
| `p128_c512` | +2.09 | 43.0%（不合格） |

按规则在选择集上选出的赢家是 p64_c640，但它在留出集上节省不足 50%，没有复现。p64_c448 优于现行的 p64_c512，这是事后对比（见 ../voc-batch-1/analysis/BATCH1_RESULTS.md）。
