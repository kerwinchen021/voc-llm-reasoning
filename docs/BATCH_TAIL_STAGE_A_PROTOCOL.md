# Authorized USD5 batch-cost pilot

2026-11-11, `panfeng-jiang`. The user replied“继续” to the concrete StageA
proposal: add at mostUSD5 and increase the cumulative ceiling from55 to60.
StageB's additionalUSD15 is **not** authorized. All previous expense records carry
forward, starting from the last closed conservative planningUSD53.404725. This
is a planning guard, not an invoice or verified coupon balance.

## Fixed design before GPU use

Use one temporary NVIDIA L4, pinned Qwen3-0.6B FP16 solver,256-token checkpoint,
5632 remaining tokens and4096 final-answer cap. Preserve the two original stopped
VMs/disks. A copied environment image provides offline weights/dependencies;
no new NAT router or internet model download is needed. New GPU allocation is at
most approximately four hours including a shutdown cushion. Provider STOP and
guest shutdown are independent of the parent/SSH connection.

The prospective bank contains128 new training questions plus32 disjoint smoke
questions, all drawn from GSM8K's train split after excluding previous fitting,
evaluation and historical question IDs. It is not the official test split. Both
banks and all configurations are hashed before collection. Runtime-only sizing
chooses128/96/64 training questions from the first complete eight-question block,
reserving4200 seconds for training, measurements and preservation. Correctness
does not determine sample size. An incomplete collection is not scored as a
completed pilot.

Each training block has12 uniform contexts (six eligible action types ×two
repeats) and eight mixed contexts. Verify is available only when an executable
arithmetic check exists. Uniform outcomes supply paired action-success and token
targets; all mixed contexts supply actual allocated batch-time/latency labels.
All unsuccessful answers remain; runtime errors abort rather than being replaced.

## Training change

Train the separate rank8/alpha16 q/v LoRA encoder and64-unit action head on the
previous512 fitting questions plus the new complete bank. The solver stays
frozen. Four outer new-question folds plus one final fit use four epochs,
adapter/head LR1e-4/5e-4 and fixed seeds142..145/final142. The changed loss is
masked BCE +0.1 cost Huber +0.5 squared action-minus-reference success error
+0.1 gain-sign ranking. It directly trains the quantity needed to decide whether
changing an action preserves or improves quality. No smoke result chooses the
loss, epochs, seeds or configuration.

The19-feature paired batch-cost model is recalibrated using OOF action values
and the new measured resource contexts. Empirical resource buffers use grouped
resource folds. This is not a universal coverage guarantee or nested validation
of the entire representation-learning pipeline.

## Ten same-question pilot controls

Four fixed continuation budgets0/128/512/1536; Fixed Verify512; the previously
trained LoRA budgeted1/1 policy; new point-quality-floor plans with cost ratios
.9/1/1.1 (latency ratio1); and the new risk-adjusted quality floor at1/1.
The primary is new point-floor1/1 versus Fixed512. The stricter risk policy and
simple Verify control remain even if they outperform the primary.

Old and new learned controllers share one batched exact-prefix BF16 feature
implementation. This charges one encoder call over eight sequences, instead of
eight serialized feature calls. The old comparator uses its original weights
and decisions with this shared extraction implementation; it is a serving
adaptation, not a bitwise replay of its prior timings. Regional GPU price is
updated for both methods if the available L4 region differs. Actual measured
costs include feature/CPU planning/persistence/tool/final-answer work. Means of
request latency are never divided by eight.

Training-bank timing8 fixes whether a complete smoke32 measurement fits before
any smoke generation. Otherwise, save the completed training/calibration stage
and stop. Source/model/causal states are preserved before opening smoke outcomes
locally. A32-question smoke is exploratory development evidence with wide
uncertainty, not a paper-level confirmation or evidence of universal dominance.
Previous and new cohorts are not pooled into one accuracy frontier.

The requested three views remain equal-accuracy money/time requirements,
equal-resource accuracy and jointly constrained accuracy. Actual configurations
and mixture estimates must be distinguished. Full prior-paper reproduction is
still pending; see[baseline status](BASELINE_COMPARISON_STATUS.md).

## Gates and budget

Archive raw outcomes and trained adapter/head weights, verify labels/decisions/
traces/resources, stop and confirm the GPU, then publish all results and clean
only the new temporary VM/disk/image. The original two stopped disks remain.
Stop after this pilot if nonfallback decisions do not preserve useful observed
quality; StageB never starts automatically.

At the conservativeUSD1.10/hour guard, reserveUSD4.40 for at most four hours plus
USD0.60 for storage/network/shutdown. Failed capacity requests also consume
planning reserve and reduce available runtime. The full authorized new stage
cannot exceedUSD5 or the cumulativeUSD60 limit. A persistent request marker
prevents restarting the allowance through another output directory.
