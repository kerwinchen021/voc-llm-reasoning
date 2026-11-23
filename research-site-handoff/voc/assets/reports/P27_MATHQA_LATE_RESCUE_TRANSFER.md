# Transporting a late-action gate between development panels

The 512-question validation comparison uses its frozen 768-token
VERIFY policy, as reported in [P26](P26_MATHQA_VALIDATION_REPLICATION.md).
This analysis uses the two older panels only. The original
reasoner and Q estimator remain frozen. At the 768-token finalization limit,
184 states have paid continuations for both VERIFY and RESTART. The two
actions disagree in correctness on 41 states. The counts are 23 correct
only under VERIFY, 18 correct only under RESTART, 13 correct under both
and 130 incorrect under both. Selecting the better of the two observed
branches with hindsight would recover 18 correctness errors relative to
VERIFY across the 1,824 full paired states. This is a finite-sample count.

We fit two ridge regressions for RESTART minus VERIFY correctness and generated
tokens. The inputs are the original Q margin and action scores, repetition in
the last 256 paid tokens, and a checked arithmetic witness. We train on one
entire panel and evaluate on the other, then reverse. The two seeds for each
question stay together. Each learned policy's cost penalty is set on its
training panel against the predicted incremental token budget of a fixed
50/50 policy. Each test outcome is an expectation over observed branches.

| Test panel | Policy | Accuracy change vs fixed 50/50, pp | Generated tokens per question vs fixed 50/50 |
| --- | --- | ---: | ---: |
| 512 questions | VERIFY | +0.195 [−0.195, +0.635] | −3.06 |
| 512 questions | Greedy, fitted ridge | −0.098 [−0.537, +0.342] | −0.25 |
| 512 questions | Softmax, temperature 0.04 | −0.064 [−0.417, +0.285] | −0.11 |
| 512 questions | Softmax, temperature 0.16 | −0.066 [−0.244, +0.095] | −0.00 |
| 400 questions | VERIFY | +0.062 [−0.500, +0.625] | −3.44 |
| 400 questions | Greedy, fitted ridge | −0.312 [−0.938, +0.250] | −0.16 |
| 400 questions | Softmax, temperature 0.04 | −0.080 [−0.462, +0.262] | −0.35 |
| 400 questions | Softmax, temperature 0.16 | −0.059 [−0.240, +0.081] | −0.14 |

Action ranking on disagreements is 45.0% and 57.1%, compared with 60.0% and
52.4% for a constant training-panel ranking. The incremental token-cost MAE
is at most 0.41 token for either the contextual model or a constant predictor.
The features transfer less consistently for correctness than for cost. Even
with a budget calibrated from paired branches, the two fitted softmax rules
have lower held accuracy point estimates than fixed 50/50 on both panels.
The primary validation policy stays frozen. The paired intervals resample
whole questions. Realized expected token budgets are shown alongside accuracy.
Wall time for these new selectors has yet to be measured.

A follow-up is frozen before reviewing validation outcomes. It runs
VERIFY, RESTART, fixed 50/50, deterministic argmax and softmax on the same
unresolved prefixes. Argmax and softmax share the fitted scores and the
cost penalty. Each arm has two new continuation draws with randomized
execution order and an observed time and token ledger. The comparison
matches expected added time using the current prefix as the common anchor.

Two low-cost alternatives were screened on the earlier panels. Explicit
numerical answer declarations never led to an earlier exit at the four
registered checkpoints. Reordering adjacent operands by local word roles
made one additional proposal, and no rule passed the accuracy and token
selection across the panels. Both results retain the frozen validation
policy.

A bounded distributional cost forecast also uses these older panels. At
the post-Q checkpoint its best tested weighted absolute percentage errors
are 22.79% and 22.87% on the 512- and 400-question panels. The selected
linear comparators give 21.18% and 22.64%, respectively. The held comparison
keeps the prespecified linear cost forecasts.

## Independent sample size

In the earlier v67 comparison, the 448 paired question-level correctness
differences had a standard deviation of 0.266 after averaging two seeds per
question. With this historical variance, a simple normal approximation gives
95% interval half widths of about 2.30 pp at 512 questions, 1.88 pp at 768,
and 1.46 pp at 1,280. Detecting a 0.1 pp nonzero effect with 80% power would
take on the order of 556,000 equally variable questions under the same
approximation. The +0.1 pp requirement is used as a per-seed point-estimate
threshold. Population-level gains are assessed with the paired intervals.
These planning estimates precede any review of the v68 outcomes.
An exposure scan reserves a separate extension of 896 eligible author
validation questions. The 1,872 question IDs in previous MathQA cohorts
are excluded, along with matching groups and identified local aliases.

- [Prospective matched rescue addendum](../research/stochastic_voc/mathqa-official-validation-replication-v1/STOCHASTIC_RESCUE_ADDENDUM.json)
- [Extension exposure audit](../research/stochastic_voc/mathqa-official-validation-extension-v1/EXPOSURE_AUDIT.json)
- [Development cost-model audit](../outputs/stochastic-mathqa-budget-distribution-v1-development/AUDIT.json)

- [Development audit](../outputs/stochastic-mathqa-late-rescue-transfer-v1-development/AUDIT.json)
- [Frozen diagnostic specification](../outputs/stochastic-mathqa-late-rescue-transfer-v1-development/REGISTRATION.json)
- [Earlier v67 timed audit](../outputs/stochastic-mathqa-late-actions-timed-v1-metal/AUDIT.json)
