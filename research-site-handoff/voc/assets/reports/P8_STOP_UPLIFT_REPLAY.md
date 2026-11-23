# Selecting additional reasoning relative to STOP

Qwen3-0.6B uses the original 4,608-token budget, prefix features and action
executor. The new CPU-fit rule separately predicts each action's correctness
uplift over STOP and complete output-token cost. On 96 older questions it
fits ridge models for paired correctness differences and log-ridge models
for tokens. Five question-disjoint folds supply the predictions used to
select one of 12 penalty and margin pairs. The final model and choice rule
are sealed before replaying the evaluation paths.

The selected penalty is 0.2 and the margin is 0.05. On out-of-fold training
predictions, accuracy is 66.67% versus the original greedy's 65.63%. Both
training repeats gain 1.04 percentage points. Outputs increase from 543.69
to 654.13 per question. The 10% saving gate fails. On the 32 reused v6
development questions the gain is 1.56 points, with 14.70% more outputs.
This leaves the incumbent in place.

| Strategy on 48 archived v49 questions | Accuracy | Complete output tokens per question |
| --- | ---: | ---: |
| Original70 greedy | 75.00% | 575.47 |
| Fixed VERIFY with STOP fallback | 77.78% | 603.36 |
| Training-calibrated fixed mixture | 77.08% | 577.34 |
| Sealed STOP-uplift rule | 79.17% | 659.59 |
| Same rule excluding RESTART, post-hoc replay | 77.78% | 582.83 |

The sealed rule gains 4.17 accuracy points relative to original70 greedy
with a paired 95% interval of [-1.39, 9.72] points. It uses 14.62% more
outputs. Selected-action token WAPE on realized continuations is 12.15%.
The study's earlier independent-action mean WAPE measures a different
estimand.

The rule selects RESTART on 37 of 144 states. These decisions add
11,654 outputs and four net correct trials relative to greedy on the same
states. After inspecting that decomposition, we remove RESTART from the
action mask and keep the coefficients and decision threshold fixed.
The replay reaches the same observed 77.78% as fixed VERIFY at 3.40% fewer
tokens. The paired 95% saving interval is [-0.05%, 6.91%] and the accuracy
interval is [-2.08, 2.08] points. Relative to original70 greedy, the
restricted rule gains 2.78 points and uses 1.28% more tokens.

The 48-question archive was previously evaluated. These comparisons reuse
its action paths and execution components. The restricted rule is an
exploratory ablation. A fresh paired evaluation can test its stability and
the effect of explicitly budgeting RESTART. The 80-question confirmation
set remains sealed.

Evidence is in `artifacts/stochastic-stop-uplift-v1`. Reproduce the sealed
fit using `python -m stochastic_voc.stop_uplift --output <new path>` in an
environment with NumPy and SciPy. The replay rebuilds the baseline and
audits its registered archive before comparing outcomes.
