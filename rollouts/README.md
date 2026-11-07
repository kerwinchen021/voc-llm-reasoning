# Counterfactual rollouts — planned, not implemented

At each selected checkpoint, fork eligible actions from the identical
saved prefix and remaining budget. Run repeated continuations per action
with recorded random seeds and comparable downstream policies.

Save the problem and prefix identifiers, action, eligibility, generated
answer, offline correctness, and measured incremental/full costs. Pair
action outcomes within each prefix for value learning and ranking.

Specify how action-value labels are estimated and how costs are normalized.
Do not substitute independently regenerated prefixes for the same state.

Ground truth supplies offline labels only. Partition data by original
problem and keep held-out GSM8K/MATH-500 evaluation problems out of
controller training and hyperparameter selection.
