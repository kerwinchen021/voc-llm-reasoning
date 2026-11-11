# Three experiments: training-side preview only

These descriptive comparisons use the complete audited timing16 data: the same
16 **training questions** measured under all59 configurations. They do not use
the new independent evaluation, which is still running on64 questions per
configuration. There are only two common eight-question blocks, so no reliable
interval or independent superiority claim is made here. The exact report is
[`DEVELOPMENT_THREE_EXPERIMENTS.json`](../artifacts/global-gpu-study-20261110/DEVELOPMENT_THREE_EXPERIMENTS.json),
with input-audit and analysis-source hashes. Earlier8/16-question previews remain
unchanged; this report must also be retained if independent findings disagree.

The comparator is the full35-configuration measured baseline pool, including
the accuracy-only control, rather than Fixed512 alone. The candidate pool has
24 positive-resource-price VoC settings. Envelopes allow input-independent
expected mixtures of measured strategies. Fractional accuracies such as76.56%
are mixture expectations, not additional real answers. Family-envelope selection
is exploratory; the primary direct pair remains the predeclared
BatchVoC(cost.1, latency.05) versus Fixed512/batch8.

## 1. Equal accuracy: required money and mean response time

Positive savings favor VoC; negative values favor the baseline envelope.
Money is GPU USD per1,000 warm served questions, computed from observed shared
batch wall, not an invoice. Time is actual mean per-request response time.

| Target sample accuracy | Baseline GPU USD/1,000 | VoC GPU USD/1,000 | GPU saving | Baseline seconds | VoC seconds | Time saving |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 60% | 0.42788 | 0.47570 | -11.18% | 12.2606 | 12.8760 | -5.02% |
| 70% | 0.45745 | 0.51636 | -12.88% | 13.8659 | 14.2865 | -3.03% |
| 75% | 0.57572 | 0.54346 | 5.60% | 15.1871 | 15.2268 | -0.26% |
| 80% | 1.13682 | 0.57057 | 49.81% | 21.2562 | 16.8186 | 20.88% |

The money-minimizing and latency-minimizing mixtures are separate solutions.
Savings in the two columns must not be attributed to one jointly feasible
controller. Low-accuracy targets currently favor the baseline; the apparent
high-accuracy advantage requires independent confirmation.

## 2. Equal one-dimensional budget: attainable sample accuracy

| Budget reference | Baseline envelope | VoC envelope | VoC difference |
| --- | ---: | ---: | ---: |
| Fixed512 GPU cap: USD0.75087/1,000 | 76.56% | 81.25% | +4.69pp |
| PrimaryVoC GPU cap: USD0.57848/1,000 | 75.02% | 81.25% | +6.23pp |
| Fixed512 mean-latency cap: 24.0487s | 81.25% | 81.25% | 0.00pp |
| PrimaryVoC mean-latency cap: 17.2165s | 76.67% | 81.25% | +4.58pp |

Each row constrains only its named resource. It does not enforce the other cap.
The raw direct primary comparison remains13/16 correct versus12/16, with22.96%
lower GPU cost and28.41% lower mean response time. That direct comparison and
the stronger baseline envelope answer different questions.

## 3. Both money and time constrained

Both caps below scale relative to the observed Fixed512/batch8 reference.
The joint linear program maximizes sample accuracy subject to both caps.

| Cap multiplier | GPU USD/1,000 cap | Mean seconds cap | Baseline | VoC | Difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.75 | 0.56315 | 18.0366 | 74.47% | 78.63% | +4.16pp |
| 1.00 | 0.75087 | 24.0487 | 76.56% | 81.25% | +4.69pp |
| 1.25 | 0.93859 | 30.0609 | 78.23% | 81.25% | +3.02pp |

These are conditional empirical expected-mixture envelopes, not newly deployed
models or a fitted preference loss. The final independent figures will use the
same envelope definitions, preserve all actual measurements, and include
infeasible regions and paired-block uncertainty where applicable. No U-shape
or universal VoC win is imposed.

## Recomputing these numbers

Take `summary.configurations` from the passed timing audit. The committed
`scripts.analyze_batch_tradeoff.groups` supplies the35/24 baseline/candidate
indices. For each group, call `one_dimensional(rows, metric, targets,
inverse=True)` for experiment1 and `one_dimensional(rows, metric, [cap])` for
experiment2. `scripts.plot_batch_tradeoff.surface(rows, [dollar_cap],
[latency_cap])[0,0]` gives experiment3's exact constrained optimum. Savings are
`100*(1-VoC_resource/baseline_resource)`; accuracy differences are
`100*(VoC_accuracy-baseline_accuracy)` percentage points. The JSON preserves all
unrounded values and the exact referenced resource caps.

Feature and controller work remain inside observed service costs. Model loading,
training, idle, CPU/RAM, storage and network are separately accounted session
expenses. This is one frozen0.6B solver and one hardware/serving setup, not a
reproduction or superiority claim against the two proposal papers.
