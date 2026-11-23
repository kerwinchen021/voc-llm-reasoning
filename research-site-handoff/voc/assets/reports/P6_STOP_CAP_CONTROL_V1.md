# Does the observed prefix identify a cheaper answer cap?

The five actual budgets share the same observed prompt and reasoning tokens
for all 128 v6 questions. Within the reused 32-question development table,
choosing both budget and action for each question in hindsight reaches the
old greedy accuracy plus 0.1 points at 401.77 outputs per question, a 33.98%
saving. The solution uses STOP everywhere and chooses different answer caps.
It knows the recorded outcomes when assigning a cap.

Using one repeat to choose the cap and action, then using only the other
repeat to score the chosen pair, gives these results:

| Selection repeat | Accuracy on the other repeat | Full output tokens |
| --- | ---: | ---: |
| 0 | 68.7500% | 420.21 |
| 1 | 48.5375% | 406.15 |

Both accuracies fall below the 70.4125% floor. The same questions appear in
both panels. Within a question, v6 intentionally uses different action
continuation seeds across budgets. The hindsight optimum can select a
fortunate continuation as well as a useful cap. The experiment therefore
measures a possible cost range on the recorded table, with no identifiable
causal estimate of what changing the cap would do to a particular sample.

A separate CPU control learns the correctness difference and full token cost
of STOP for each budget using the causal prefix features. It uses grouped
out-of-fold predictions on 96 training questions and an eight-penalty menu
fixed before fitting. None of the eight recipes reaches the training gate
of +0.1 points and 10% fewer outputs versus B4608 STOP. The observed
accuracy differences range from -0.52 to -3.65 points. Output savings range
from 2.07% to 3.32%. The registered fallback is B4608 STOP, yielding 71.875%
at 471.39 full outputs on the 32 reused questions. Its conditional
full-output WAPE is 16.79%.

The fixed cap selected on training results, B2000, illustrates the shift.
It leads B4608 STOP by 1.04 points at 2.24% fewer outputs on the 96 questions,
but yields 64.06% at 459.03 outputs on reused development. B4608 scores
71.88%, a difference of 7.81 points with a pointwise paired question interval
from 0.0 to 17.19 points. Neither comparison demonstrates independent
performance. These results motivate comparing stronger observable-state
signals, matched sampling noise, and changed observation depth separately.

Evidence: `artifacts/stochastic-budget-workload-v1/CROSS_BUDGET_ORACLE_RECONSTRUCTION.json`
and `artifacts/stochastic-stop-cap-control-v1/{SUMMARY,AUDIT}.json`. The
full cross-budget LP reproduces the original diagnostic exactly. The STOP
control re-run reproduces every prediction summary and selected cap.

## Conditional next measurement

After the frozen online comparison, if budget choices remain of interest,
measure STOP at several actual answer caps on identical prefixes with matched
explicit backend answer seeds. The current executor derives its backend seed
from a state ID that includes the budget. Passing the same outer seed does
not create a matched answer draw. A separate registered acquisition adapter
can record an explicit answer seed and call the same original runtime on the
same finalization prompt, with only the cap varying. Preserve both measured
execution costs and the exact untruncated token IDs where available.

First verify cap-prefix parity on a small training-only panel with actual
generation at each cap. Even if shorter generated sequences match truncated
longer ones token-for-token, separately measured runs are necessary for
hardware time. Generation-count projections and measured timing remain
distinct. The primary 48-question comparison keeps its originally registered
continuation seeds and four actions.
