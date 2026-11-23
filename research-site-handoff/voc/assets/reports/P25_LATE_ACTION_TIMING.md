# Whole-path timing with two new seeds

448 repeated MathQA questions and 896 paired states. The local schedule includes a period of shared GPU use.

| Policy | Accuracy | Generated tokens | Seconds per question |
| --- | ---: | ---: | ---: |
| Original70 | 63.39% | 926.60 | 7.167 |
| VERIFY | 67.08% | 591.93 | 4.369 |
| RESTART | 66.85% | 597.07 | 4.387 |

VERIFY changes accuracy by +3.68 points (95% interval [+1.34, +6.03]). The seed effects are +4.24, +3.12 points. The policy saves 36.12% output and 39.04% measured time.
RESTART changes accuracy by +3.46 points (95% interval [+1.12, +5.69]). The seed effects are +3.57, +3.35 points. The policy saves 35.56% output and 38.79% measured time.

At 4.369 measured seconds per question, VERIFY changes accuracy relative to RESTART by +0.67 points (95% interval [-0.07, +1.40]). Its difference from equal-probability batch selection is +0.38 points ([-0.04, +0.80]). Matching interpolates complete measured outcomes with a capped anchor.

All 2,688 policy outputs and generated-token counts were rechecked.

- [Timed audit](../outputs/stochastic-mathqa-late-actions-timed-v1-metal/AUDIT.json)
- [Cost forecasts](../outputs/stochastic-mathqa-late-actions-timed-v1-metal/COST_FORECAST_AUDIT.json)
- [Regrading](../outputs/stochastic-mathqa-late-actions-timed-v1-metal/RECHECK.json)
