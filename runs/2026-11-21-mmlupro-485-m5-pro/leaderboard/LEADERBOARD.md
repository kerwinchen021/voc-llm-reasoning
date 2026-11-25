# VoC leaderboard (development panels)

Accuracy delta vs Original70 in percentage points and generated-token saving, per panel (MMLU-Pro 477 dev, TabMWP 623 author-train; seeds 103303/103307). Gate per panel: Δ ≥ +0.1 pp and saving ≥ 50%. Development data only: a full row here is a candidate for independent validation, not a gate pass. Regenerate with `python3 make_leaderboard.py`.

| rank | method | gate panels | worst Δpp | mean Δpp | min saving % | CI>0 panels | mmlupro477/103303 | mmlupro477/103307 | tabmwp623/103303 | tabmwp623/103307 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `batch.p64_c448·same-hw` | 4/4 | +2.31 | +3.55 | 53.3 | 1/4 | +2.73 / 53.3% ✓ | +2.31 / 54.1% ✓ | +4.17 / 55.6% ✓ | +4.98 / 57.8% ✓ |
| 2 | `fixed_a448·same-hw` | 4/4 | +2.10 | +3.23 | 53.5 | 1/4 | +2.31 / 53.5% ✓ | +2.10 / 54.7% ✓ | +3.53 / 55.7% ✓ | +4.98 / 57.9% ✓ |
| 3 | `batch.p64_c480·same-hw` | 4/4 | +2.10 | +3.81 | 52.3 | 2/4 | +3.35 / 52.3% ✓ | +2.10 / 53.7% ✓ | +4.49 / 55.1% ✓ | +5.30 / 57.3% ✓ |
| 4 | `batch.p64_c416·same-hw` | 4/4 | +1.89 | +3.25 | 54.0 | 1/4 | +1.89 / 54.0% ✓ | +2.10 / 55.2% ✓ | +3.05 / 56.2% ✓ | +5.94 / 58.4% ✓ |
| 5 | `v60_full·same-hw` | 4/4 | +1.89 | +3.96 | 51.7 | 1/4 | +3.35 / 51.7% ✓ | +1.89 / 52.7% ✓ | +4.49 / 54.6% ✓ | +6.10 / 56.8% ✓ |
| 6 | `batch.p64_c384·same-hw` | 4/4 | +1.26 | +2.93 | 55.0 | 1/4 | +2.10 / 55.0% ✓ | +1.26 / 55.9% ✓ | +2.73 / 56.9% ✓ | +5.62 / 59.1% ✓ |
| 7 | `fixed_a448` | 4/4 | +0.84 | +2.75 | 54.7 | 1/4 | +3.56 / 55.5% ✓ | +0.84 / 55.6% ✓ | +1.61 / 54.7% ✓ | +4.98 / 57.4% ✓ |
| 8 | `signals_online·same-hw` | 4/4 | +0.84 | +3.54 | 54.2 | 2/4 | +2.73 / 56.1% ✓ | +0.84 / 56.3% ✓ | +4.82 / 54.2% ✓ | +5.78 / 54.2% ✓ |
| 9 | `fixed_a384·same-hw` | 4/4 | +0.63 | +3.21 | 55.6 | 1/4 | +2.73 / 55.6% ✓ | +0.63 / 56.5% ✓ | +3.53 / 57.0% ✓ | +5.94 / 59.1% ✓ |
| 10 | `v60_full` | 4/4 | +0.63 | +3.48 | 53.6 | 2/4 | +4.61 / 53.8% ✓ | +0.63 / 53.6% ✓ | +2.57 / 53.6% ✓ | +6.10 / 56.3% ✓ |
| 11 | `archived·same-hw` | 4/4 | +0.21 | +3.09 | 54.5 | 1/4 | +2.52 / 54.8% ✓ | +0.21 / 55.8% ✓ | +4.01 / 54.5% ✓ | +5.62 / 55.9% ✓ |
| 12 | `archived` | 3/4 | +0.00 | +2.69 | 54.1 | 0/4 | +4.19 / 55.4% ✓ | +0.00 / 54.9% | +2.25 / 54.1% ✓ | +4.33 / 55.8% ✓ |
| 13 | `batch.p32_c512·same-hw` | 3/4 | -0.21 | +2.37 | 54.3 | 1/4 | +0.21 / 54.3% ✓ | -0.21 / 56.6% | +3.53 / 60.9% ✓ | +5.94 / 61.8% ✓ |
| 14 | `batch.p48_c448·same-hw` | 3/4 | -0.42 | +2.52 | 55.7 | 0/4 | +2.31 / 55.7% ✓ | -0.42 / 56.2% | +4.33 / 59.5% ✓ | +3.85 / 61.1% ✓ |
| 15 | `signals·same-hw` | 3/4 | -0.42 | +2.60 | 55.5 | 1/4 | +1.68 / 55.8% ✓ | -0.42 / 55.6% | +4.33 / 55.5% ✓ | +4.82 / 57.5% ✓ |
| 16 | `fixed_a384` | 3/4 | -0.63 | +2.73 | 56.0 | 1/4 | +3.98 / 57.5% ✓ | -0.63 / 57.4% | +1.61 / 56.0% ✓ | +5.94 / 58.7% ✓ |
| 17 | `signals@50.5` | 3/4 | -1.26 | +1.60 | 50.1 | 0/4 | +2.52 / 50.1% ✓ | -1.26 / 50.9% | +1.12 / 52.5% ✓ | +4.01 / 51.9% ✓ |
| 18 | `signals@52` | 3/4 | -1.47 | +1.67 | 53.5 | 1/4 | +1.89 / 54.1% ✓ | -1.47 / 53.8% | +1.61 / 53.5% ✓ | +4.65 / 53.5% ✓ |
| 19 | `fixed_a320·same-hw` | 2/4 | -1.89 | +1.04 | 58.6 | 1/4 | -0.84 / 58.6% | -1.89 / 59.2% | +1.44 / 58.9% ✓ | +5.46 / 60.9% ✓ |
| 20 | `signals` | 3/4 | -1.89 | +1.71 | 55.2 | 1/4 | +2.31 / 56.4% ✓ | -1.89 / 56.3% | +1.44 / 55.2% ✓ | +4.98 / 56.0% ✓ |
| 21 | `signals_online` | 3/4 | -2.10 | +1.42 | 54.4 | 1/4 | +1.68 / 56.3% ✓ | -2.10 / 55.4% | +1.28 / 54.4% ✓ | +4.82 / 55.2% ✓ |
| 22 | `batch.p80_c448·same-hw` | 3/4 | -2.31 | +2.27 | 50.6 | 1/4 | -2.31 / 50.6% | +2.10 / 52.3% ✓ | +2.89 / 51.4% ✓ | +6.42 / 52.6% ✓ |
| 23 | `signals_online@52` | 3/4 | -2.31 | +1.28 | 50.1 | 1/4 | +2.31 / 53.3% ✓ | -2.31 / 51.2% | +0.48 / 50.9% ✓ | +4.65 / 50.1% ✓ |
| 24 | `fixed_a320` | 2/4 | -3.14 | +0.56 | 58.0 | 1/4 | +0.42 / 60.4% ✓ | -3.14 / 60.0% | -0.48 / 58.0% | +5.46 / 60.4% ✓ |
| 25 | `random_matched_to_signals·same-hw` | 1/4 | -7.78 | -2.88 | 55.5 | 0/4 | +0.49 / 55.6% ✓ | -0.40 / 55.5% | -7.78 / 55.5% | -3.83 / 57.4% |
| 26 | `random_matched_to_signals` | 0/4 | -9.27 | -4.06 | 55.2 | 0/4 | -4.11 / 56.5% | -1.66 / 56.3% | -9.27 / 55.2% | -1.20 / 56.0% |
| 27 | `random_matched_to_signals@50.5` | 0/4 | -9.76 | -5.89 | 50.0 | 0/4 | -9.28 / 50.0% | -4.33 / 50.9% | -9.76 / 52.5% | -0.20 / 51.9% |
| 28 | `ext.nothinking[only]·4090` | 0/4 | -12.04 | -9.83 | 71.1 | 0/4 | -9.43 / 72.0% | -9.01 / 71.1% | -12.04 / 74.2% | -8.83 / 76.1% |
| 29 | `random_matched_to_signals@52` | 1/4 | -13.82 | -6.46 | 53.6 | 0/4 | -8.56 / 54.2% | -13.82 / 53.8% | +2.57 / 53.6% ✓ | -6.03 / 53.8% |
| 30 | `ext.s1_budget[tuned]·4090` | 0/4 | -18.24 | -13.65 | 51.7 | 0/4 | -18.24 / 58.5% | -18.24 / 57.5% | -10.11 / 51.7% | -8.03 / 54.2% |
| 31 | `ext.es_conv[tuned]·4090` | 0/4 | -18.87 | -12.81 | 50.4 | 0/4 | -18.87 / 55.0% | -16.98 / 50.4% | -8.67 / 56.0% | -6.74 / 59.3% |
| 32 | `ext.dynasor[tuned]·4090` | 0/4 | -19.50 | -14.14 | 54.9 | 0/4 | -19.08 / 58.0% | -19.50 / 56.4% | -9.63 / 54.9% | -8.35 / 57.8% |
| 33 | `ext.dynasor[paper_default]·4090` | 0/4 | -21.80 | -15.97 | 61.9 | 0/4 | -21.80 / 63.1% | -21.38 / 61.9% | -11.40 / 63.4% | -9.31 / 64.8% |
| 34 | `batch.p64_c640·same-hw` | 3/4 | +4.19 | +4.92 | 49.6 | 2/4 | +4.19 / 49.6% | +4.40 / 50.6% ✓ | +5.30 / 53.0% ✓ | +5.78 / 55.4% ✓ |
| 35 | `ext.native_full[only]·4090` | 0/4 | +2.73 | +6.19 | -75.6 | 3/4 | +2.73 / -60.8% | +5.66 / -64.7% | +6.90 / -75.6% | +9.47 / -65.0% |
| 36 | `batch.p128_c512·same-hw` | 0/4 | +2.09 | +4.08 | 43.0 | 1/4 | +2.52 / 43.0% | +4.19 / 45.4% | +2.09 / 43.4% | +7.54 / 43.9% |
| 37 | `archived@52` | 3/4 | +0.42 | +2.58 | 49.9 | 0/4 | +3.98 / 52.9% ✓ | +0.42 / 51.9% ✓ | +1.77 / 49.9% | +4.17 / 53.5% ✓ |
| 38 | `archived@50.5` | 3/4 | +0.21 | +2.43 | 48.1 | 0/4 | +3.56 / 51.5% ✓ | +0.21 / 50.7% ✓ | +1.61 / 48.1% | +4.33 / 53.0% ✓ |
| 39 | `ext.deer[tuned_no_saving]·4090` | 0/4 | +0.00 | +6.18 | -32.5 | 2/4 | +0.00 / -14.1% | +0.63 / -17.1% | +10.27 / -32.5% | +13.80 / -23.9% |
| 40 | `ext.native_short[only]·4090` | 0/4 | -0.21 | +6.46 | -39.6 | 2/4 | -0.21 / -22.9% | +0.84 / -25.5% | +10.59 / -39.6% | +14.61 / -31.4% |
| 41 | `ext.codestop[tuned_no_saving]·4090` | 0/4 | -0.84 | +4.82 | -15.7 | 2/4 | -0.84 / 4.3% | -0.42 / -0.9% | +8.67 / -15.7% | +11.88 / -7.8% |
| 42 | `ext.deer[paper_default]·4090` | 0/4 | -1.47 | +3.52 | -16.6 | 2/4 | -1.47 / -5.3% | -0.84 / -8.7% | +6.74 / -16.6% | +9.63 / -9.1% |
| 43 | `ext.codestop[paper_default]·4090` | 0/4 | -1.68 | +3.20 | -9.7 | 2/4 | -1.26 / 7.1% | -1.68 / 2.1% | +6.58 / -9.7% | +9.15 / -2.5% |
| 44 | `signals_online@50.5` | 2/4 | -1.68 | +1.90 | 48.5 | 1/4 | +2.52 / 51.8% ✓ | -1.68 / 51.1% | +1.61 / 50.2% ✓ | +5.14 / 48.5% |
| 45 | `ext.halt_entropy[tuned_no_saving]·4090` | 0/4 | -3.56 | +3.76 | -21.4 | 2/4 | -3.56 / -12.6% | -2.10 / -14.8% | +8.19 / -21.4% | +12.52 / -13.4% |
| 46 | `ext.es_conv[paper_default]·4090` | 0/4 | -4.40 | +2.85 | -24.2 | 2/4 | -4.40 / -16.1% | -3.14 / -16.3% | +8.83 / -24.2% | +10.11 / -17.9% |

## Methods

- `batch.p64_c448·same-hw`: v60 cascade with native prefix 64 and answer cap 448 (batch package). Hardware: both RTX 5090. Source: `../voc-batch-2/analysis/BATCH2_SCORES.json`.
- `fixed_a448·same-hw`: v60 stream, stop at answer token 448 and read out the option. Hardware: both RTX 5090. Source: `../v60-signal/analysis/V60_SIGNAL_ANALYSIS_O70_5090.json`.
- `batch.p64_c480·same-hw`: v60 cascade with native prefix 64 and answer cap 480 (batch package). Hardware: both RTX 5090. Source: `../voc-batch-2/analysis/BATCH2_SCORES.json`.
- `batch.p64_c416·same-hw`: v60 cascade with native prefix 64 and answer cap 416 (batch package). Hardware: both RTX 5090. Source: `../voc-batch-2/analysis/BATCH2_SCORES.json`.
- `v60_full·same-hw`: v60 bounded cascade, cap 512 (64-token prefix, capped answer, candidate/repair, late option choice). Hardware: both RTX 5090. Source: `../v60-signal/analysis/V60_SIGNAL_ANALYSIS_O70_5090.json`.
- `batch.p64_c384·same-hw`: v60 cascade with native prefix 64 and answer cap 384 (batch package). Hardware: both RTX 5090. Source: `../voc-batch-2/analysis/BATCH2_SCORES.json`.
- `fixed_a448`: v60 stream, stop at answer token 448 and read out the option. Hardware: v60: RTX 5090; Original70: RTX 5070 Ti. Source: `../v60-signal/analysis/V60_SIGNAL_ANALYSIS.json`.
- `signals_online·same-hw`: same, lambda controlled online per batch of 8 (saving target 55%). Hardware: both RTX 5090. Source: `../v60-signal/analysis/V60_SIGNAL_ANALYSIS_O70_5090.json`.
- `fixed_a384·same-hw`: v60 stream, stop at answer token 384 and read out the option. Hardware: both RTX 5090. Source: `../v60-signal/analysis/V60_SIGNAL_ANALYSIS_O70_5090.json`.
- `v60_full`: v60 bounded cascade, cap 512 (64-token prefix, capped answer, candidate/repair, late option choice). Hardware: v60: RTX 5090; Original70: RTX 5070 Ti. Source: `../v60-signal/analysis/V60_SIGNAL_ANALYSIS.json`.
- `archived·same-hw`: same policy with read-out and position features only (no token signals) (saving target 55%). Hardware: both RTX 5090. Source: `../v60-signal/analysis/V60_SIGNAL_ANALYSIS_O70_5090.json`.
- `archived`: same policy with read-out and position features only (no token signals) (saving target 55%). Hardware: v60: RTX 5090; Original70: RTX 5070 Ti. Source: `../v60-signal/analysis/V60_SIGNAL_ANALYSIS.json`.
- `batch.p32_c512·same-hw`: v60 cascade with native prefix 32 and answer cap 512 (batch package). Hardware: both RTX 5090. Source: `../voc-batch-1/analysis/BATCH1_SCORES.json`.
- `batch.p48_c448·same-hw`: v60 cascade with native prefix 48 and answer cap 448 (batch package). Hardware: both RTX 5090. Source: `../voc-batch-2/analysis/BATCH2_SCORES.json`.
- `signals·same-hw`: VoC stop/continue/switch on the v60 stream, token signals, lambda fitted offline (saving target 55%). Hardware: both RTX 5090. Source: `../v60-signal/analysis/V60_SIGNAL_ANALYSIS_O70_5090.json`.
- `fixed_a384`: v60 stream, stop at answer token 384 and read out the option. Hardware: v60: RTX 5090; Original70: RTX 5070 Ti. Source: `../v60-signal/analysis/V60_SIGNAL_ANALYSIS.json`.
- `signals@50.5`: VoC stop/continue/switch on the v60 stream, token signals, lambda fitted offline (saving target 50.5%). Hardware: v60: RTX 5090; Original70: RTX 5070 Ti. Source: `../v60-signal/analysis/V60_SIGNAL_ANALYSIS_T0.505.json`.
- `signals@52`: VoC stop/continue/switch on the v60 stream, token signals, lambda fitted offline (saving target 52%). Hardware: v60: RTX 5090; Original70: RTX 5070 Ti. Source: `../v60-signal/analysis/V60_SIGNAL_ANALYSIS_T0.52.json`.
- `fixed_a320·same-hw`: v60 stream, stop at answer token 320 and read out the option. Hardware: both RTX 5090. Source: `../v60-signal/analysis/V60_SIGNAL_ANALYSIS_O70_5090.json`.
- `signals`: VoC stop/continue/switch on the v60 stream, token signals, lambda fitted offline (saving target 55%). Hardware: v60: RTX 5090; Original70: RTX 5070 Ti. Source: `../v60-signal/analysis/V60_SIGNAL_ANALYSIS.json`.
- `signals_online`: same, lambda controlled online per batch of 8 (saving target 55%). Hardware: v60: RTX 5090; Original70: RTX 5070 Ti. Source: `../v60-signal/analysis/V60_SIGNAL_ANALYSIS.json`.
- `batch.p80_c448·same-hw`: v60 cascade with native prefix 80 and answer cap 448 (batch package). Hardware: both RTX 5090. Source: `../voc-batch-2/analysis/BATCH2_SCORES.json`.
- `signals_online@52`: same, lambda controlled online per batch of 8 (saving target 52%). Hardware: v60: RTX 5090; Original70: RTX 5070 Ti. Source: `../v60-signal/analysis/V60_SIGNAL_ANALYSIS_T0.52.json`.
- `fixed_a320`: v60 stream, stop at answer token 320 and read out the option. Hardware: v60: RTX 5090; Original70: RTX 5070 Ti. Source: `../v60-signal/analysis/V60_SIGNAL_ANALYSIS.json`.
- `random_matched_to_signals·same-hw`: uninformed random mix of the same actions at the same cost (saving target 55%). Hardware: both RTX 5090. Source: `../v60-signal/analysis/V60_SIGNAL_ANALYSIS_O70_5090.json`.
- `random_matched_to_signals`: uninformed random mix of the same actions at the same cost (saving target 55%). Hardware: v60: RTX 5090; Original70: RTX 5070 Ti. Source: `../v60-signal/analysis/V60_SIGNAL_ANALYSIS.json`.
- `random_matched_to_signals@50.5`: uninformed random mix of the same actions at the same cost (saving target 50.5%). Hardware: v60: RTX 5090; Original70: RTX 5070 Ti. Source: `../v60-signal/analysis/V60_SIGNAL_ANALYSIS_T0.505.json`.
- `ext.nothinking[only]·4090`: external baseline nothinking (-; only), replayed on native Qwen3 thinking (ext-baselines-A). Hardware: both RTX 4090. Source: `../ext-baselines-a/analysis/EXT_A_SCORES_prelim2seeds.json`.
- `random_matched_to_signals@52`: uninformed random mix of the same actions at the same cost (saving target 52%). Hardware: v60: RTX 5090; Original70: RTX 5070 Ti. Source: `../v60-signal/analysis/V60_SIGNAL_ANALYSIS_T0.52.json`.
- `ext.s1_budget[tuned]·4090`: external baseline s1_budget (B=320; tuned), replayed on native Qwen3 thinking (ext-baselines-A). Hardware: both RTX 4090. Source: `../ext-baselines-a/analysis/EXT_A_SCORES_prelim2seeds.json`.
- `ext.es_conv[tuned]·4090`: external baseline es_conv (k=3; tuned), replayed on native Qwen3 thinking (ext-baselines-A). Hardware: both RTX 4090. Source: `../ext-baselines-a/analysis/EXT_A_SCORES_prelim2seeds.json`.
- `ext.dynasor[tuned]·4090`: external baseline dynasor (I=128,k=2; tuned), replayed on native Qwen3 thinking (ext-baselines-A). Hardware: both RTX 4090. Source: `../ext-baselines-a/analysis/EXT_A_SCORES_prelim2seeds.json`.
- `ext.dynasor[paper_default]·4090`: external baseline dynasor (I=64,k=3; paper default), replayed on native Qwen3 thinking (ext-baselines-A). Hardware: both RTX 4090. Source: `../ext-baselines-a/analysis/EXT_A_SCORES_prelim2seeds.json`.
- `batch.p64_c640·same-hw`: v60 cascade with native prefix 64 and answer cap 640 (batch package). Hardware: both RTX 5090. Source: `../voc-batch-2/analysis/BATCH2_SCORES.json`.
- `ext.native_full[only]·4090`: external baseline native_full (-; only), replayed on native Qwen3 thinking (ext-baselines-A). Hardware: both RTX 4090. Source: `../ext-baselines-a/analysis/EXT_A_SCORES_prelim2seeds.json`.
- `batch.p128_c512·same-hw`: v60 cascade with native prefix 128 and answer cap 512 (batch package). Hardware: both RTX 5090. Source: `../voc-batch-1/analysis/BATCH1_SCORES.json`.
- `archived@52`: same policy with read-out and position features only (no token signals) (saving target 52%). Hardware: v60: RTX 5090; Original70: RTX 5070 Ti. Source: `../v60-signal/analysis/V60_SIGNAL_ANALYSIS_T0.52.json`.
- `archived@50.5`: same policy with read-out and position features only (no token signals) (saving target 50.5%). Hardware: v60: RTX 5090; Original70: RTX 5070 Ti. Source: `../v60-signal/analysis/V60_SIGNAL_ANALYSIS_T0.505.json`.
- `ext.deer[tuned_no_saving]·4090`: external baseline deer (lam=0.99; tuned no saving), replayed on native Qwen3 thinking (ext-baselines-A). Hardware: both RTX 4090. Source: `../ext-baselines-a/analysis/EXT_A_SCORES_prelim2seeds.json`.
- `ext.native_short[only]·4090`: external baseline native_short (-; only), replayed on native Qwen3 thinking (ext-baselines-A). Hardware: both RTX 4090. Source: `../ext-baselines-a/analysis/EXT_A_SCORES_prelim2seeds.json`.
- `ext.codestop[tuned_no_saving]·4090`: external baseline codestop (thr=0.99,rmin=0.9,steps=1,delta=0.7,tau=6.0; tuned no saving), replayed on native Qwen3 thinking (ext-baselines-A). Hardware: both RTX 4090. Source: `../ext-baselines-a/analysis/EXT_A_SCORES_prelim2seeds.json`.
- `ext.deer[paper_default]·4090`: external baseline deer (lam=0.95; paper default), replayed on native Qwen3 thinking (ext-baselines-A). Hardware: both RTX 4090. Source: `../ext-baselines-a/analysis/EXT_A_SCORES_prelim2seeds.json`.
- `ext.codestop[paper_default]·4090`: external baseline codestop (thr=0.95,rmin=0.9,steps=1,delta=0.55,tau=9.5; paper default), replayed on native Qwen3 thinking (ext-baselines-A). Hardware: both RTX 4090. Source: `../ext-baselines-a/analysis/EXT_A_SCORES_prelim2seeds.json`.
- `signals_online@50.5`: same, lambda controlled online per batch of 8 (saving target 50.5%). Hardware: v60: RTX 5090; Original70: RTX 5070 Ti. Source: `../v60-signal/analysis/V60_SIGNAL_ANALYSIS_T0.505.json`.
- `ext.halt_entropy[tuned_no_saving]·4090`: external baseline halt_entropy (theta=0.02; tuned no saving), replayed on native Qwen3 thinking (ext-baselines-A). Hardware: both RTX 4090. Source: `../ext-baselines-a/analysis/EXT_A_SCORES_prelim2seeds.json`.
- `ext.es_conv[paper_default]·4090`: external baseline es_conv (k=10; paper default), replayed on native Qwen3 thinking (ext-baselines-A). Hardware: both RTX 4090. Source: `../ext-baselines-a/analysis/EXT_A_SCORES_prelim2seeds.json`.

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

## voc-batch-2（2026-11-23 23:45，同硬件，规则事先写定）
赢家 `p64_c416`；它和预先指定的 `p64_c448` 在留出集上都是 4/4 过门，这是第一次按规则选出的赢家得到复现。全部题目上：p64_c448 最差格 +2.31，最低节省 53.3%；p64_c416 为 +1.89，54.0%；p64_c480 为 +2.10，52.3%。前缀 48 和 80 都更差。详见 ../voc-batch-2/analysis/BATCH2_RESULTS.md。

## 种子复现 voc-batch-3（2026-11-24 05:05，新种子 103311 / 103313，同硬件）
按事先规则：p64_c448 只过了 3/4 格（MMLU 种子 103313 为 +0.00），**种子复现不成功**；p64_c416 也是 3/4，p64_c512 为 4/4（最低节省 50.5%）。四个种子合并后：MMLU-Pro 三者约 +1.4 到 +2.1 pp，区间刚好碰到 0；TabMWP 约 +5 pp，区间远离 0。batch-2 中 448 优于 512 的结论没有复现。详见 ../voc-batch-3/analysis/BATCH3_RESULTS.md。
