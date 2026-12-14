# Paired short-CONTINUE confirmation on the unit cohort

On 129 native CONTINUE states from the 816-question unit cohort, the
registered Q-gap threshold selects a fresh 256-versus-512 comparison. All
258 branches reuse their paid native prefixes. Each branch uses the same
640-token finalization and retains VERIFY and conditional RESTART.

| CONTINUE cap | Correct / 129 | Full generated tokens | Measured seconds after the prefix |
| --- | ---: | ---: | ---: |
| 256 | 66 | 115,189 | 401.42 |
| 512 | 69 | 146,459 | 546.54 |

Shortening CONTINUE saves 26.55% of measured branch time. It removes
32,379 continuation tokens and adds 1,109 tokens in finalization and
terminal rescue. The short branches call VERIFY 28 times and RESTART
four times. The long branches call those actions 25 and three times.
Twelve paired answers improve and fifteen worsen. Re-executing the long
branch agrees with 117 of the 129 original batch grades and 41 of the
129 generated-token bills.

Substituting the short branches into the unchanged whole-cohort cascade
gives 63.48% accuracy and 560.11 emitted tokens per question. Relative to
Original70 this is +0.12 points [−1.53, +1.84] and 36.72% fewer generated
tokens. Its two seed effects are +0.00 and +0.25 points. The first seed
misses the +0.10-point goal.

The same paid short branches match 116 exact native states and sampling
seeds in the percent-template arm. Replacing those branches gives 64.95%
accuracy, 532.01 tokens per question, and 39.89% fewer generated tokens
than Original70. The seed gains are +1.10 and +2.08 points, and the pooled
gain is +1.59 points [−0.25, +3.49]. The v72 separately measured full
percent arm has 65.38% accuracy and 549.08 tokens per question. The
branch substitution moves that operating point by −0.43 accuracy points
and −17.07 generated tokens per question. Reaching 50% requires a further
89.47 generated tokens per question.

- [129-context paired acquisition and regrading](../outputs/stochastic-mathqa-unit-short-continue-v1-metal/AUDIT.json)
- [Exact-state percent-policy reconstruction](../outputs/stochastic-mathqa-unit-short-continue-v1-metal/PERCENT_POLICY_REPLAY.json)
- [Whole-policy unit measurements](P44_MATHQA_UNIT_TRANSFER.md)
