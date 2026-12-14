# Training-only controller diagnostics, 11 November 2026

These are development checks on the first64 completely collected **training**
questions, with384 older questions used only for fitting. The frozen128-question
training collection and subsequent independent v2 study continue unchanged at
source`70fe454`. No new independent-test outcomes were opened for this work.

Each candidate uses four outer question-block folds and three inner folds for
parameter selection. Because several designs were explored on the same64
questions, these results are exploratory and cannot substitute for confirmation.
Accuracy is the mean of four uniform-action Monte Carlo labels per question.
Token savings use those same labels, including checkpoint tokens; mixed-plan
GPU-dollar and latency improvements have **not** been measured for these models.

| Development design | MC accuracy | Change vs Fixed512 | Full-token savings |
| --- | ---: | ---: | ---: |
| Fixed512 reference | 77.3438% | — | — |
| Original guarded v2 | 77.3438% | 0.0000pp | 0.00% |
| Paired resource regression, guarded | 77.3438% | 0.0000pp | 0.00% |
| Paired resources, budget-constrained allocation without accuracy floor | 75.7813% | -1.5625pp | 8.74% |
| Same allocation plus boosted value candidates | 75.7813% | -1.5625pp | 8.74% |
| Additional reasoning-progress features | 76.1719% | -1.1719pp | 8.95% |
| Frozen next-token head confidence | 70.7031% | -6.6406pp | 11.39% |
| Decision-focused inner model selection | 74.6094% | -2.7344pp | 12.41% |

The guarded models fell back to Fixed512 for all eight validation blocks. Removing
the quality floor permits a measurable accuracy/token tradeoff but does not yet
show a matched-resource advantage. The new confidence features slightly improve
probability MSE while worsening the selected policy: probability regression alone
is an insufficient model-selection objective. Direct policy-based selection also
failed to recover the reference accuracy in outer validation. We retain all these
findings rather than promoting a development winner.

Paired resource regression fits within-block, same-repeat differences against
the uniform512 measurement, with nonnegative coefficients and weak absolute
reference anchors. This tests whether absolute timing noise obscures resource
differences. It did not improve the observed action-resource errors here.

The confidence experiment reuses the cached1024-dimensional hidden states and
the pinned Qwen3 tied embedding tensor. It requires no additional generation or
GPU feature forwards. The resulting eight untempered next-token statistics are
not calibrated answer-correctness probabilities. Input hashes, all seven full
reports and subset derivation records are in
[development64](../artifacts/joint-voc-20261111/development64/SUMMARY.json).
The snapshot manifest explicitly identifies a64-question derivative; it does not
claim that the original128-question collection was already complete.

## Optional representation-learning prototype

`scripts/lora_value_controller.py` implements a separate Qwen3-0.6B value encoder
with rank8 LoRA on q/v projections and a64-unit value head. The answering LLM
remains unchanged. Masked probability, token/input-cost and within-prefix ranking
losses use only existing counterfactual training labels. Controller computations,
if deployed, must enter the full GPU-cost and latency ledger.

CPU checks demonstrate learnable adapter gradients, unchanged frozen weights,
exact-prefix padding and independent NumPy value-head reproduction. They **do
not** establish GPU training feasibility or model quality. No LoRA language-model
training has started. The only supported command-line entry is the CPU self-test;
paid training still requires a separately frozen study driver and fresh validation.
The existing v2 worker never imports this prototype.

`train_lora_action_values.py` now provides the fixed training function for a
protected driver: four four-epoch outer fits, one final fit on all512 training
questions, OOF probability/cost diagnostics and resource calibration from the
existing608 training batches. It rejects partial training snapshots and shared
GPUs with insufficient free memory. This function has not run on the GPU.

Any follow-up must carry forward the complete cumulative expense ledger, preserve
the USD55 project ceiling, include enough allowance for training **and** fresh
evaluation, and retain provider/guest shutdown protection. The already running
v2 study takes priority. If the remaining allowance cannot cover confirmation,
this prototype remains documented development work.

Validation:214 local tests pass. The pinned Torch2.9 CPU-only adapter/head check
also passes; its exact source hashes and numerical tolerance are recorded in
[LORA_CPU_SELF_TEST.json](../artifacts/joint-voc-20261111/development64/LORA_CPU_SELF_TEST.json).
