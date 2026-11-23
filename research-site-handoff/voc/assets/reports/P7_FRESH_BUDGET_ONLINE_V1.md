# Frozen policies on fresh GSM8K questions

Qwen3-0.6B, 48 fresh development questions, two actual remaining-token budgets
and three prefix seeds per question. The original five-head linear VoC
architecture and all controller weights were frozen. The 4,000-token fits used
24 GSM8K training questions and 32 calibration questions. The original70
baseline used 70 training questions and 30 calibration questions at 4,608.
The independent reference collected four continuation draws per feasible
action at 24 prespecified 4,000-token states.

| Policy | Observed accuracy | Full output tokens per question | Component seconds per question |
| --- | ---: | ---: | ---: |
| Original70 greedy at 4,608 | 75.00% | 575.47 | 15.897 |
| Same-fit greedy at 4,000 | 75.00% | 666.82 | 17.424 |
| Deterministic reference mode at 4,000 | 73.38% | 542.33 | 14.138 |
| Reference sampler at 4,000 | 76.62% | 683.27 | 17.903 |
| Ordinary Softmax at 4,000 | 77.78% | 771.43 | 20.273 |
| Fixed STOP at 4,608 | 74.31% | 473.84 | 13.013 |
| Frozen fixed mixture, expected | 74.77% | 519.03 | 14.132 |

The deterministic mode saves 18.67% of full tokens and 18.86% of measured
component time relative to its own greedy fits. The paired 95% intervals are
[10.23%, 25.91%] and [10.82%, 25.93%]. The paired accuracy change is
−1.62 percentage points [−5.32, +2.08]. Each fit has a negative accuracy
point difference. Relative to original70 greedy, the mode saves 5.76% tokens
and 11.07% time, with the same −1.62 point accuracy change. Fixed STOP uses
17.66% fewer tokens than original70, with −0.69 accuracy points
[−4.17, +2.08]. The reference sampler uses 11.43% fewer tokens than
ordinary Softmax [5.54%, 15.88%], with −1.16 accuracy points [−5.79, +3.47].
Both registered advancement gates fail on accuracy. The reserved 80
confirmation questions remain sealed.

The separate action-conditioned cost predictor uses standardized prefix
features and log-ridge regression with penalty 100. Its independent
expected-cost WAPE is 10.14%. Mean predicted and observed cost are 789.99
and 794.37 tokens. WAPE against single realized chosen actions is 15.56%.

## When randomization helps

On the independent reference, the sampler recovers 0.1283 utility through
relative error correction and sacrifices 0.1016 estimated utility. The net
gain versus same-fit greedy is +0.0268 [−0.0056, +0.0659]. Comparison with
the deterministic mode gives −0.0010 [−0.0304, +0.0277]. Comparison with the
training action prior alone gives −0.0024 [−0.0132, +0.0078], alongside
35.03 fewer expected tokens [16.75, 54.24 fewer].

When greedy chooses CONTINUE, the estimates for all three fits are positive
(+0.0289, +0.0307, +0.0260). Each fit contributes six states. Two of the
three pointwise 95% intervals are entirely positive. This subgroup is a
candidate for a larger follow-up. The prespecified margin, head-spread and
head-disagreement splits retain uncertainty across fits.

## Acquisition and reproduction

The raw audit verified 288 online states, 944 online forks, 3,456
committed policy records, and 312 reference forks. The two sessions ran on
the same retained Panfeng RTX 3090. Full question groups were recovered
using the same model, checkpoints, budget settings, and seeds after the
first slot reached its deadline. Recorded physical output is at least
742,992 tokens, including persisted discarded work. Combined acquisition
wall time excluding model startup is 5.53 hours. Estimated active rental
from the displayed rate is US$1.31 across the two slots, with storage and
bandwidth separate. Vast accepted the final idle Stop request and retained
the instance and disk.

The audited results and figures are under `artifacts/stochastic-budget-online-v1`.
Both archive hashes, the recovery registration and the original protocol
link the composite evaluation to the exact recorded runs. Cross-budget
timing can reflect session drift. Time measures per-path components on
the specified runtime. The fixed mixture time is a weighted estimate.
