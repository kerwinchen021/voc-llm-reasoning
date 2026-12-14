# LoRA VoC: final fresh-cohort results

The predeclared LoRA budgeted1/1 controller answered95/128 questions correctly
(74.22%), versus92/128 (71.88%) for Fixed512 on the same fresh questions. It used
2.75% fewer GPU dollars and14.23% less mean response time. This is a promising
point estimate against the registered fixed-budget reference, not evidence of
universal or statistically established accuracy/cost superiority. Accuracy and
dollar-saving intervals include zero. Compared with the frozen v2 controller
remeasured on these questions, the new primary saved money/time but answered two
fewer questions correctly.

## What was trained and measured

Execution source was frozen in`90f7a09701c52cce6ddc5d3ebe40ba5c0cf8c3cb`.
The pinned FP16 Qwen3-0.6B answering LLM stayed frozen. A separate BF16 encoder
trained1,216,850 parameters: rank8/alpha16 LoRA on the q/v projections at all28
layers, plus an action-value head using the last hidden state and18 causal
numeric features. It predicts success and token/input costs for Stop,
Continue128/512/1536, Verify512 and Restart512. The budgeted planner considers
predicted dollars and mean latency jointly. The model is a single-checkpoint
controller, not a demonstrated repeated sequential stopping policy.

Training used512 fitting questions, four outer fits and a final fit, with four
fixed epochs and no outcome-selected hyperparameters. The128 OOF questions
calibrated uncertainty and the resource model. No new counterfactual rollout
collection was purchased. All adapter/head weights, fold assignments, OOF
features, predictions and calibration artifacts are retained; pretrained solver
weights are not uploaded. Full training audit passed.

The new bank contains128 questions held out from GSM8K's official **train**
split, excluding earlier study cohorts and all512 fitting questions. It is
different from the earlier v2 independent128 bank. Accuracy scores from those
two banks must not be pooled or used as a before/after improvement estimate.
This is not an official GSM8K test or MATH-500 result.

All12 configurations completed1,536 requests in192 batches with zero runtime
errors. The source, model and every causal decision/feature were pushed in
`6e7f72037da4b8e6fd00c5f3ff8d103b72cd4dbd` before opening outcomes. Full grading,
exact predictions, trace, token, price and resource audits passed. Whole-policy
online measurements regenerate checkpoints:124/128 primary checkpoints match
Fixed512, and all four mismatches remain. No outcome-selected retry or exclusion
was made. Primary discordances include eight wins and five losses, for a net
three-question gain. One loss had a mismatched checkpoint; no pure intervention
effect is claimed from this whole-policy comparison.

## Direct comparisons and uncertainty

GPU dollars use the regional catalog GPU rate times complete allocated batch
wall time, divided by questions. Mean response latency is **not** divided by8.
Feature extraction, CPU planning, decision I/O, verification, and complete final
answers count. These GPU-only deployment estimates differ from full-VM session
expenses, which also cover training, loading and idle time.

| Same fresh128 questions, batch8 | Correct | Accuracy | GPU USD/1,000 | Mean seconds | Full generated tokens/question |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed0 | 84 | 65.63% | 0.386412 | 11.3419 | 449.66 |
| Fixed128 | 89 | 69.53% | 0.435601 | 14.4769 | 571.01 |
| Fixed256 | 91 | 71.09% | 0.506860 | 17.5293 | 690.85 |
| Fixed512, primary reference | 92 | 71.88% | 0.651367 | 22.2211 | 878.81 |
| Fixed768 | 98 | 76.56% | 0.813577 | 25.3903 | 1006.73 |
| Fixed1024 | 99 | 77.34% | 0.965203 | 28.0831 | 1119.21 |
| Fixed1536 | 101 | 78.91% | 1.258077 | 31.9270 | 1274.39 |
| Frozen v2 guarded1/1 | 97 | 75.78% | 0.660274 | 22.6189 | 877.22 |
| LoRA accuracy-only | 96 | 75.00% | 1.196949 | 29.3396 | 1151.34 |
| LoRA budgeted0.75/0.75 | 90 | 70.31% | 0.643436 | 14.7111 | 567.69 |
| **LoRA budgeted1/1, primary** | **95** | **74.22%** | **0.633458** | **19.0598** | **738.48** |
| LoRA budgeted1.25/1.25 | 97 | 75.78% | 0.888727 | 23.1053 | 899.40 |

| Primary effect versus Fixed512 | Estimate | Paired-block95% interval |
| --- | ---: | ---: |
| Accuracy difference | +2.34pp | [-3.91,+8.59]pp |
| GPU-dollar saving | +2.75% | [-0.20,+5.90]% |
| Mean-response-time saving | +14.23% | [+10.35,+17.68]% |
| Full-token saving | +15.97% | [+12.31,+19.30]% |

The predeclared secondary contrast versus frozen v2 is-1.56pp accuracy
([-9.38,+5.47]pp),4.06% GPU-dollar saving ([1.38,6.82]%) and15.73% mean-time
saving ([12.02,19.11]%). Faster/cheaper is accompanied by a lower observed score;
accuracy equivalence or noninferiority has not been established.

Intervals use10,000 common eight-question-block bootstrap draws over16 blocks,
with one serving repeat. They are pointwise descriptive intervals, not
simultaneous population guarantees or a model of all serving-time variability.
The highest observed new LoRA accuracy is75.78% at1.25/1.25. The primary1/1 is
the most useful fixed-reference tradeoff point, not the highest-accuracy point.
The earlier v2 Utility80.47% is from another bank and remains separately reported
in[the v2 report](JOINT_VOC_V2_RESULTS.md); it was not evaluated on this new bank.
The previously shared81.25%/49.81%-cost-saving preview used only16 training
questions, as documented in[the development preview](BATCH_VOC_DEVELOPMENT_PREVIEW.md).
It is not an independent final result.

![Primary contrast with uncertainty](../artifacts/lora-voc-20261111/figures/primary-contrast-intervals.png)

## The three controlled experiments

Frontier comparisons use all four LoRA configurations versus all eight controls,
including the remeasured old v2 controller. They allow **expected mixtures of
measured policies**: an interior accuracy such as73.05% is an empirical
mixture-envelope estimate, not a newly run controller. The stricter3-vs9 check
puts accuracy-only LoRA among the controls and preserves the same direction at
the Fixed512 caps. These family/frontier comparisons are exploratory.

| Experiment | Final fresh128-question finding |
| --- | --- |
| **1. Equal accuracy** | At least75% sample accuracy: LoRA needsUSD0.761/1,000 versus baseline0.632, **20.39% more GPU cost**. Independently minimizing mean time gives21.08s versus21.60s, **2.40% less time**. These are separate optimizations, not one policy realizing both. Joint resample feasibility is73.78%; no unconditional95% interval.80% is not reached by either family. |
| **2. Equal money or time** | At the primary'sUSD0.633/1,000 cap:74.22% versus75.04%, **-0.82pp** (95%[-7.47,+4.64]). At its19.06s mean-time cap:74.22% versus73.05%, **+1.17pp** (95%[-3.95,+5.28]). At Fixed512's more permissive caps, the differences are-1.21pp for dollars and-0.04pp for time. |
| **3. Both caps** | AtUSD0.633/1,000 and19.06s jointly:74.22% versus73.05%, **+1.17pp** (95%[-5.27,+5.24]). At Fixed512'sUSD0.651/1,000 and22.22s joint caps:74.33% versus75.48%, **-1.15pp**;99.42% resample feasibility, so no unconditional95% interval. |

Positive direct improvement over Fixed512 does not imply improvement over the
entire baseline frontier. For example, mixtures involving the remeasured old v2
controller improve the dollar frontier, while the new primary is more useful
under a tighter time cap. The data support a conditional cost/accuracy/time
tradeoff rather than dominance under every condition.

![Equal accuracy resource requirements](../artifacts/lora-voc-20261111/figures/experiment-1-equal-accuracy.png)

![Equal resource attainable accuracy](../artifacts/lora-voc-20261111/figures/experiment-2-equal-budget.png)

![Joint resource empirical contours](../artifacts/lora-voc-20261111/figures/experiment-3-joint-resources.png)

Blue isoaccuracy contours are solutions of expected-mixture allocation over
measured points. Red paths condition on both caps scaling relative to Fixed512;
they are not universally optimal model trajectories. The contours do not come
from an invented preference penalty or a required U-shape. All12 measurements,
dominated points, baseline-favored regions and infeasible cells remain. Dense
grids and bounded descriptive fits create no extra observations and do not
determine reported savings. Six figure sets include PNG, PDF and SVG exports;
all six PNGs were visually inspected.

## What improved and what still limits batch8

The primary now makes varied decisions:35 Stop,15 Continue128,50 Continue512,
27 Restart512 and1 Verify512. The old guarded v2 choseContinue512 on all128.
The feature/controller overhead is paid:5.94 feature seconds plus2.05 planning
seconds across16 primary batches. Total primary batch allocation fell from
Fixed512's434.42s to422.48s, explaining why dollar savings are much smaller than
the per-request mean-time savings.

The0.75 setting is an important negative result:567.69 mean full tokens and
14.71s mean response still costUSD0.643/1,000, more than the1/1 setting's0.633.
Its mean within-batch maximum full tokens is1091.44 versus1038.88 for1/1, and
its allocated batch wall time is429.13s versus422.48s. This is consistent with
mixed-action stragglers; maximum full tokens is only a descriptive proxy, not a
measured causal critical path. The current model does not guarantee that a lower
predicted budget lowers physical GPU cost. All figures retain this nonmonotonicity.

Next work should improve **batch physical-cost prediction and allocation**, then
test whether it moves the whole frontier: use trace-derived completion features,
train on more paired counterfactual states and serving repeats, and compare an
action-aware/rolling scheduler while charging queue wait. Validate changes on
training data before another fresh held-out confirmation. Larger independent
samples, multiple seeds/models, the official test split and MATH-500 are still
needed. Faithful implementations of the proposal's paper baselines are also
needed before claiming improvement over those papers. No new paid run starts
as part of this closeout.

## Reproducibility and cumulative budget

The complete37MB private archive has SHA256
`e0b82e99f1faa812908ea87ad117b3f7e66f60371bd38c7bf91dd0f42ac464a9`.
All94 imported raw files preserve their archive hashes. The serving controller
SHA is`8048fbe42ee01e6008b538ec9347b9b771d2bba4b2dbdd0647857e122c742f83`;
final adapter/head SHA is
`907c0750e76fac28c3cad296d5aa8362e7098c565aa90f2206901777ebac38d4`.
All223 local unit checks passed. All39 choice-sealed files were verified against
the pre-outcome Git commit; every generated figure/table hash was also verified.
The GPU ran from15:53:20.273 to17:54:47.793UTC on2026-11-11 and is stopped.

This session adds7288 rounded allocated seconds at a conservativeUSD1.10/hour
guard, orUSD2.226889, after carrying prior planningUSD51.077836 and aUSD0.10
reserve. Cumulative conservative planning is **USD53.404725<55**. The session's
catalog full-VM estimate is separate from its GPU-only figure costs. Planning
is not an invoice or a verified coupon balance. Temporary resource cleanup is
complete: this round's temporary VM,100GB boot disk and copied image were deleted
only after archive verification and the full-results push in`f8751de`. Provider
queries confirm their absence, zero routers/reserved addresses/pending operations,
and the two original VMs stillTERMINATED. Their two100GB disks are preserved and
may continue storage charges. See[cleanup verification](../artifacts/lora-voc-20261111/CLEANUP_VERIFIED.json).

- [Protocol](LORA_VOC_CONFIRMATION_PROTOCOL.md)
- [Training audit](../artifacts/lora-voc-20261111/TRAINING_PHASE_AUDIT.json)
- [Full audit](../artifacts/lora-voc-20261111/AUDIT.json)
- [Analysis and all intervals](../artifacts/lora-voc-20261111/analysis.json)
- [Three-experiment table](../artifacts/lora-voc-20261111/tables/three-experiment-summary.md)
- [All measured points](../artifacts/lora-voc-20261111/figures/measurements.csv)
- [Secondary previous-controller CSV](../artifacts/lora-voc-20261111/tables/secondary-previous-controller.csv)
- [Strict objective3-vs9 CSV](../artifacts/lora-voc-20261111/tables/objective-isolation-3-vs-9.csv)
- [Batch diagnostics](../artifacts/lora-voc-20261111/BATCH_DIAGNOSTICS.json)
- [Allocation closeout](../artifacts/lora-voc-20261111/FINAL_ALLOCATION.json)
- [Raw and output validation](../artifacts/lora-voc-20261111/RESULTS_VALIDATION.json)
