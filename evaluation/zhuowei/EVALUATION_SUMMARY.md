# MATH-500 evaluation summary

Evaluation by Zhuowei Chen · [Final results and cases](../../results/README.md) · [Analysis notebook](../replication.ipynb)

On two disjoint MATH-500 cohorts (100 and 123 questions), frozen v68 token-first saved 15–16% of generated tokens and 1.5–1.7 seconds per attempt relative to the same Qwen3-0.6B pipeline with early exit disabled. Accuracy fell by 4–5 percentage points. At comparable token cost, the learned policy's accuracy advantage over a randomized stopping schedule shrank from 3.00 points in the first study to 0.41 points in the replication. Both paired 95% intervals included zero.

## What was evaluated

| Study | Design | Observed outcome |
| --- | --- | --- |
| Initial Qwen3 pilot | 10 MATH-500 questions, 256 or 768 reasoning tokens plus a separate final-answer allowance | 8/10 versus 6/10 correct. These 10 questions are included in the first legacy cohort. |
| Legacy four-action controller | 50 initial questions and 50 additional Level 4–5 questions. Compared fixed-budget CoT, fixed actions, confidence stopping and budgeted SelfAssess. | Controller versus fixed RESTART was 61% versus 61% on the first 50 and 46% versus 47% on the hard 50. The controller saved about 1% of generated tokens on each cohort. |
| v68 operating modes | 50 held-out questions, two seeds, six methods including three v68 modes, no early exit, a fixed cap and confidence stopping | Balanced matched no early exit at 49%, saving 1.29% of generated tokens. Token-first achieved 47%, saving 14.24%. |
| v68 versus a development-selected fixed cap | Seven candidate answer caps on 24 development questions. The strongest within the token tolerance was 384. Tested on 100 fresh questions with two paired seeds. | v68 84/200 versus fixed 76/200. Accuracy difference +4.00 pp (95% interval −1.00 to +9.00). Mean generated tokens 389.75 versus 398.86. |
| Learned versus randomized stopping | Random schedule calibrated on development cost. The two stopping policies and the full-budget reference each had a 512-token answer cap. Tested on another 100 fresh questions. | v68 81/200 versus random 75/200. Accuracy difference +3.00 pp (−1.00 to +7.50). Full-budget reference 91/200. |
| Independent replication | Frozen policies and calibration, two seeds, all 123 remaining locally unexposed questions | v68 102/246 versus random 101/246. Accuracy difference +0.41 pp (−3.66 to +4.47). Full-budget reference 112/246. Both stopping policies actively stopped 53 times. |

The four v68 test cohorts cover 373 distinct questions and 2,338 scored model runs across all policies. Development, calibration and example replays are excluded from these counts. The legacy model was trained on GSM8K and made a single four-action choice per question. The v68 experiments evaluated a token-level STOP/CONTINUE controller.

## Evaluation contributions

- Constructed held-out cohorts, fixed policy settings before test inference, paired model seeds and checked thinking-prefix hashes. Applied the same Math-Verify scoring to all policies and retained invalid answers as misses.
- Measured generated tokens, input plus generated tokens, end-to-end solve time and controller overhead. Selected the fixed-cap baseline on development data and calibrated the state-blind schedule using token costs. Computed paired uncertainty by resampling entire questions with both seeds together.
- Examined STOP outcomes against continuing the same question and seed. In the 123-question replication, v68 stopped on 53 attempts. Continuing would have corrected 11 answers, and stopping corrected one answer that continuing missed. Random stopping lost 13 and gained two.
- For the legacy model, audited action-value calibration and regret against an offline rollout oracle. A separate exploratory 30-question GSM8K replay compared paired and single-action supervision at equal action-label counts. Paired supervision saved 47.11 generated tokens per question and scored 2.33 points lower on average across five allocations.

Panfeng's original development comparison used MMLU-Pro and TabMWP. On those same development rows, token-first scored 40.82%, Original70 scored 39.25%, and the same pipeline with early exit disabled scored 43.32%. Those baselines answer different questions about the full system and the incremental effect of early stopping. [Team development table](../../controller/v68/results/dev_qwen3_0.6b_table.md)

## Evidence

- [Legacy MATH-500 cohorts](archive/README.md) and [GSM8K supervision ablation](https://github.com/kerwinchen021/voc-llm-reasoning/blob/3bbf8461524b305e2704b491bb47c8bce9502bcd/docs/ZHUOWEI_COUNTERFACTUAL_ABLATION.md)
- [v68 six-method evaluation](../../results/v68-math500-20261203/holdout/RESULTS.md)
- [Matched fixed-cap test](../../results/v68-fixed-budget-transfer/test/RESULTS.md) and [accuracy–cost figure and STOP breakdown](../../results/v68-fixed-budget-transfer/test/INTERPRETATION.md)
- [Randomized-stopping test](../../results/v68-randomized-stopping/test/RESULTS.md) and [independent replication with per-attempt scores](../../results/v68-random-stop-replication/test/RESULTS.md)
