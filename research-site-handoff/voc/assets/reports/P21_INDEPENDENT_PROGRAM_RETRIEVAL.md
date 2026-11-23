# Independent MathQA arithmetic program retrieval

512 fresh questions, two seeds, and 121 program-handled questions. Program arithmetic uses no generated tokens.

| Policy | Accuracy | Generated tokens per question | Measured execution seconds per question |
| --- | ---: | ---: | ---: |
| Original70 | 64.06% | 917.46 | 6.723 |
| Program gate | 67.38% | 723.98 | 5.530 |

Accuracy effect +3.32 percentage points [+1.45, +5.26]. Token savings 21.09%, with seed-specific accuracy effects +3.91, +2.73 points.

Weight-frozen cost forecasting uses the earlier 400 MathQA questions for the fallback and exact zero for the symbolic route. It predicts 707.63 tokens versus 723.98 measured, with 50.24% WAPE.

- [Independent audit](../outputs/stochastic-mathqa-program-confirm-v1-metal/AUDIT.json)
- [MathQA paper and data](https://aclanthology.org/N19-1245/)
