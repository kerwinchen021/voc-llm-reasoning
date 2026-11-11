# Prospective LoRA confirmation under the cumulative USD55 ceiling

This optional extension addresses a specific training-side failure: the frozen
v2 primary fell back to Fixed512 on all16 outer validation blocks. Its complete
128-question/24-configuration independent experiment continues unchanged. No
outcomes from that experiment were opened when this extension was registered.
The code and fresh question bank are frozen before fitting LoRA parameters.

## Fixed model and training design

The answering model remains the pinned FP16 Qwen3-0.6B and original inference
core, with a256-token checkpoint,5632 remaining tokens and4096 final-answer cap.
There is no short-answer prompt. A **separate** BF16 controller encoder receives
the exact checkpoint tokens, without truncation. Its backbone weights are frozen;
rank8/alpha16 LoRA updates only q/v projections at all28 layers. A64-unit head
combines the last hidden state with18 causal numeric/arithmetic features.

The existing384 cached fitting questions and128 new completed training questions
provide success, generated-token and submitted-input-token action targets. There
is no new paid rollout collection. Verification eligibility and existing uniform
four-repeat targets remain unchanged. The controller predicts six actions:
Stop, Continue128/512/1536, Verify512 and Restart512.

Training is fixed at four epochs, batch8, AdamW adapter LR1e-4/head LR5e-4,
weight decay.01 and gradient clipping1. The loss is soft-label BCE plus.1 cost
Huber plus.1 within-prefix utility ranking; ranking prices0/.05/.1/.2 are sampled
from the training RNG. No validation or test result selects epochs, rank or LR.

Four outer fits each use all384 old fitting questions and96 new questions;
their32 held questions never enter their adapter fit. These128 OOF predictions
calibrate action uncertainty and the existing nonnegative resource model. A final
encoder fits all512 questions. The serving model freezes before confirmation.
OOF accuracy/token diagnostics are training evidence, not measured deployment
money or latency improvements. Resource calibration is not a coverage guarantee.

CPU integration checks use a randomly initialized width16/28-layer Qwen model,
not pretrained weights: all56 adapter sites receive gradients, frozen weights
stay unchanged, and actual safetensors bytes are independently read with NumPy.
The real pretrained GPU training is still unexecuted at registration.

## Twelve same-question configurations

- Seven fixed continuation budgets:0/128/256/512/768/1024/1536.
- The exact previously frozen v2 primary, including its original FP16 features,
  quality floor, risk settings and paid overhead.
- LoRA accuracy-only action scoring.
- LoRA joint budgeted allocation at cost/time ratios.75/1/1.25 relative to its
  predicted Fixed512 reference. Both limits vary together in this sweep.

The primary is LoRA budgeted1/1 versus Fixed512. A predeclared secondary comparison
uses the newly measured frozen v2 primary on the **same fresh questions**.
The learned-family comparison uses four LoRA settings against eight controls.
A stricter objective comparison uses only the three budgeted settings against
nine controls, including LoRA accuracy-only. The accuracy-only control shares
the trained representation and uses resource tie-breaking; it isolates the
decision score, not a separately cost-blind training loss.

LoRA budgeted mode maximizes conservative predicted accuracy under both predicted
resource caps, without the v2 reference-accuracy floor. Its fixed risk weights
are.1/.25 and controller reserve.25 seconds. If infeasible it falls back to the
reference, retaining all paid work. Actual quality and resources can violate
predictions and are measured rather than guaranteed. The original v2 comparator
is not modified to make the new method look better.

The new128-question bank excludes every registered cohort, all512 fitting keys,
and historical artifact dataset IDs. Its64/96 prefixes are nested. Questions are
held out from the official GSM8K **train** split, not the official test leaderboard.
Eight existing training questions supply all12 configurations' timing. The
largest128/96/64 cohort satisfying
`1.25 * timing8_seconds * N/8 + 900 <= remaining protected seconds` is locked
before any confirmation generation. If none fits, no incomplete bank is promoted
to a finished test. No answer correctness determines sample size or stopping.

## Money, time and publication outputs

The original study must finish, archive successfully, stop its GPU and close its
expense ledger before this extension can start. The launcher only restarts the
same temporary L4; it cannot create another VM or overlap allocations. Fresh
official regional SKU prices, all historical charges, anotherUSD.10 reserve and
aUSD.25 shutdown cushion must fit under the cumulativeUSD55 ceiling. It refuses
to start without at least two protected hours. Provider runtime is at most three
hours, with guest shutdown ten minutes earlier and shorter phase deadlines.
All cached weights are used offline; no new NAT router is needed.

All source, resource quotes and the expense chain are pushed before training.
The controller, adapters, complete causal states and features are pushed before
opening confirmation batches. Actual GPU dollars use complete allocated batch
time per question. Mean response latency is not divided by eight. Feature
forwards, CPU planning, decision I/O, tool feedback and final answers all count.
Training, loading, idle, storage and failed requests enter session expenses
separately; catalog estimates are not a Google invoice or coupon balance.

The three analyses remain: equal-accuracy money/time requirements, equal money
or time cap accuracy, and jointly constrained accuracy surfaces/contours. All
12 observations remain, including unfavorable and dominated points. The10,000
common eight-question-block draws retain infeasibility and suppress unconditional
95% intervals where appropriate. Primary/secondary intervals are pointwise;
frontier and contour comparisons are exploratory. Descriptive fits create no new
observations and do not determine savings. These fresh-cohort points are never
pooled with older cohorts' accuracies in one estimated frontier.

The extension may show no improvement. Its evidence does not establish universal
dominance, faithful wins over the proposal's prior papers, sequential control,
cross-budget generalization, official-test or MATH-500 performance.

Implementation: `lora_study_design.py`, `restart_lora_study.py`,
`train_lora_action_values.py`, `run_lora_study.py`, `measure_lora_study.py`,
`import_lora_archive.py`, `audit_lora_study.py`, `analyze_lora_study.py` and the
shared audited three-experiment plot/table functions.
