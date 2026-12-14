# Frozen controller on 50 additional hard MATH-500 questions

These 50 previously unevaluated Level 4–5 test questions were selected by official difficulty before their outcomes were measured. All methods use the same frozen Qwen3-0.6B and the original evaluation settings. Each policy commits to an action before observing the two paired outcomes.

| Method | Correct outcomes | Accuracy | Generated tokens per question | Solver seconds per question |
| --- | ---: | ---: | ---: | ---: |
| Fixed CONTINUE (else STOP) | 49/100 | 49.0% | 1,557.17 | 36.177 |
| CoT 256 | 23/50 | 46.0% | 1,551.26 | 41.277 |
| CoT 768 | 28/50 | 56.0% | 1,522.78 | 35.382 |
| Confidence early stopping | 49/100 | 49.0% | 1,507.11 | 35.048 |
| Fixed RESTART (else STOP) | 47/100 | 47.0% | 1,663.93 | 38.257 |
| Fixed STOP | 42/100 | 42.0% | 1,130.01 | 25.663 |
| SelfAssess | 47/100 | 47.0% | 1,583.36 | 36.383 |
| Fixed VERIFY (else STOP) | 46/100 | 46.0% | 1,184.20 | 26.969 |
| Frozen VoC Controller | 46/100 | 46.0% | 1,642.88 | 37.962 |

## VoC versus fixed RESTART

The new 50 hard questions supply the fresh comparison. The original 26 hard questions were inspected before the follow-up, and the pooled 76 and individual difficulty levels provide descriptive checks. Every difference below is VoC minus fixed RESTART. Negative token or time differences indicate a saving.

| Sample | VoC accuracy | Fixed RESTART accuracy | Accuracy difference (pp) | Token difference per question | Time difference per question (s) | Actions that differed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fresh hard 50 (n=50) | 46.0% | 47.0% | -1.00 | -21.05 | -0.295 | 9 |
| Original hard 26 (n=26) | 61.5% | 63.5% | -1.92 | -6.98 | -0.102 | 2 |
| Pooled hard 76 (n=76) | 51.3% | 52.6% | -1.32 | -16.24 | -0.229 | 11 |
| Fresh Level 4 (n=27) | 66.7% | 66.7% | +0.00 | +28.07 | +0.836 | 5 |
| Fresh Level 5 (n=23) | 21.7% | 23.9% | -2.17 | -78.72 | -1.622 | 4 |

On the fresh sample, the question counts by paired score were 1 higher, 2 lower, and 47 tied for VoC. The paired 95% bootstrap intervals for the mean differences were -4.0 to +2.0 percentage points for accuracy, -72.28 to +22.33 generated tokens and -1.429 to +0.711 solver seconds per question. The bootstrap resamples whole questions (20,000 draws, seed 42) and retains all outcomes of each question together. When policies choose the same action, they share the saved outcome samples. Few score disagreements limit precision, including when an empirical interval has zero width.

All 100 fixed-budget answers and 310 paired action outcomes were regraded against the pinned official references. VERIFY was eligible on 5/50 questions. Invalid final answers count as misses. Solver seconds include the selected action, shared checkpoint and measured policy overhead. The follow-up sampled only hard questions, so a fresh hard-versus-easy effect cannot be estimated here.

[Per-question outcomes and costs](per_question.csv) · [All method means](methods.csv) · [Paired estimates](comparison.json) · [Audit and input hashes](audit.json) · [CPU replay](REPRODUCE.md)
