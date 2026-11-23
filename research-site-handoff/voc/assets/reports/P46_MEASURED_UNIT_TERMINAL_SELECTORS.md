# Measured terminal selector transfer on explicit-unit MathQA

The frozen 640-token cascade leaves 211 unresolved states in the
816-question unit cohort. Five selectors run on identical prefixes with
two fresh continuation draws each. The two fitted selectors share their
action values, fitted heads and cost penalty. All 2,110 outputs were
decoded and regraded using the pinned tokenizer.

| Terminal selector | Observed accuracy | Added seconds per question | Matched accuracy |
| --- | ---: | ---: | ---: |
| Fixed VERIFY | 63.79% | 0.0554 | 63.79% |
| Fixed RESTART | 63.60% | 0.0990 | 62.36% |
| Fixed 50/50 | 63.51% | 0.0791 | 62.69% |
| Same-score greedy | 63.79% | 0.0821 | 62.81% |
| Same-score Softmax | 63.57% | 0.0812 | 62.69% |

The time-matched comparison interpolates between the observed policy
endpoint and the common already-paid prefix. It uses 0.0554 added
seconds per original question. Fixed VERIFY leads Softmax by 1.10 points
[0.55, 1.68] and leads RESTART by 1.43 points [0.66, 2.25]. Softmax versus
same-score greedy gives −0.12 points [−0.46, +0.20]. Its difference
from fixed 50/50 is −0.01 points [−0.15, +0.14]. These intervals preserve
paired questions and both seed dimensions.

In the two predeclared state strata, the conditional expected Softmax
effect relative to greedy is +0.21 points [−3.00, +3.42] on the 155 states
near a score tie and −2.15 points [−6.22, +1.78] on the 56 farther states.
Both point effects change sign relative to the previous cohort. The
conditional effects use outputs from the paired pure actions and their
token costs. The matched whole-question comparison uses measured wall
time.

A descriptive check groups the same terminal draws by the last parseable
arithmetic equality at the cap. The available prefix gives zero correct
answers on the activated states. VERIFY recovers 98 of 422 draws with
1,560 emitted tokens, and RESTART recovers 92 with 28,568. With a valid
equality, the counts are 46 and 38 of 168. With no parseable equality,
they are 39 and 38 of 176. With an invalid equality, they are 13 and 16
of 78. The counts support VERIFY first on this workload. An invalid
equality is a candidate feature for a new cost-sensitive follow-up.

A held-cohort replay adds a skip action and fits the predicted accuracy
and emitted-token cost of each rescue. The training cohort sets the
VERIFY budget. The deterministic rule selects VERIFY on 97.63% of states
when transferring to the unit cohort and on every state in reverse
transfer. After matching generated-token spending, the Softmax rule
changes whole-question accuracy versus fixed VERIFY by −0.17 points
[−0.27, −0.09] and −0.34 points [−0.46, −0.23], respectively.
Those estimates use the paid independent branches.

- [Five-arm matched-time audit](../outputs/stochastic-mathqa-unit-rescue-transfer-v1-metal/AUDIT.json)
- [Arithmetic-state diagnostics](../outputs/stochastic-mathqa-unit-rescue-transfer-v1-metal/VERIFY_STATE_DIAGNOSTIC.json)
- [Held-cohort verification and abstention replay](../outputs/stochastic-mathqa-unit-rescue-transfer-v1-metal/SELECTIVE_TERMINAL_TRANSFER.json)
- [Earlier 512-question comparison](P28_MEASURED_STOCHASTIC_RESCUES.md)
