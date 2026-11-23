# Measuring shorter native continuations

We held Q fixed and executed both 256- and 384-token CONTINUE steps
on 117 contexts from the earlier MathQA development panels. Each policy
completed the answer at the same 640-token cap with VERIFY and conditional
RESTART. The raw generation ledgers, all 234 continuations, and their
terminal answers were regraded.

| Earlier panel | Depth | Correct | Generated tokens including paid prefix | Measured seconds after native prefix |
| --- | ---: | ---: | ---: | ---: |
| 400 questions, 58 contexts | 256 | 27 | 52,962 | 194.66 |
| 400 questions, 58 contexts | 384 | 28 | 60,334 | 227.79 |
| 512 questions, 59 contexts | 256 | 26 | 54,864 | 200.59 |
| 512 questions, 59 contexts | 384 | 29 | 61,321 | 230.14 |

The 256-token branches save 14.55% [7.53, 20.63] and 12.84%
[10.21, 15.32] of measured post-prefix time relative to 384. Their
correctness difference on the activated contexts motivates shortening
CONTINUE only where the gain estimate supports it.

The fitted rule uses 256 tokens when the original CONTINUE-minus-STOP
Q-score gap is at most 0.05. Selecting the rule in question-grouped folds
and reconstructing the complete policy from paid branches gives +0.75
and +0.50 accuracy points for the two seeds on the 400-question panel,
with 49.73% generated-token savings. The other panel gives +2.34 and
+1.37 points with 48.76% token savings. This is a development comparison.

Combining shorter CONTINUE with learned exits at 512 or 640 and optional
extension to 768 gives fitted savings of 51.48% and 50.64%. On held
folds, savings are 51.20% and 49.89%. A seed in the first panel loses
0.75 accuracy points. Transferring a rule fitted only on the other panel
loses 1.50 points on that seed. The stock 640-token policy remains the
reference in the separately registered 816-question study.

- [Regrading and component timing](../outputs/stochastic-mathqa-continuation-depth-v1-development-metal/INDEPENDENT_REGRADE.json)
- [Short-continuation selector](../outputs/stochastic-mathqa-continuation-depth-v1-development-metal/AUDIT.json)
- [Joint continuation and finalization development](../outputs/stochastic-mathqa-joint-short-paths-v1-development/AUDIT.json)
