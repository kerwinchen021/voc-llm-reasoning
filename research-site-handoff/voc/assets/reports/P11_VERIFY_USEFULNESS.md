# When to pay for VERIFY

The campaign uses Qwen/Qwen3-0.6B at revision c1899de289a04d12100db370d81485cdf75e47ca. All candidates retain an independent RESTART. The control uses the frozen original70 greedy policy and its original intervention and finalization runtime.

## Training screens

The 128 training questions include 64 historically VERIFY-eligible prefixes and 64 ineligible prefixes. Inverse sampling weights restore the source proportions. The original control averages four archived outcome draws per feasible action. Each new action has one measured draw per training state. Question-grouped folds keep cases together. The target has two parts. The accuracy gain must be at least 0.1 percentage points, and the token-saving stretch goal is 50%.

| Training variant | Accuracy change (pp) | Full generated-token saving | What changed |
| --- | ---: | ---: | --- |
| Compact terminal | +0.78 | −13.36% | A 32-token numeric finalization and short VERIFY variants |
| Non-thinking draft capped at 160 | +1.54 | −3.79% | Draft followed by optional VERIFY, RESTART or original fallback |
| Constrained arithmetic draft | +0.21 | −2.41% | Short assignments with exact arithmetic |
| Complete concise draft | +0.13 | −13.36% | A complete short solution with up to 384 generated tokens |
| Earlier native thinking checkpoints | +1.97 | 46.85% | Decision at 32 native tokens, with optional continuation to 128 and arithmetic feedback |

Each row reports the lowest-cost fitted candidate meeting the training accuracy constraint. These are five-fold development results on the same training cohort. The early-checkpoint candidate averages 314.73 tokens and 70.12% accuracy versus 592.20 and 68.15% for the original control. Fixed original-format finalization after 32 tokens averages 313.97 and 71.26% on that cohort. Fixed continuation plus arithmetic feedback when available averages 362.48 and 72.92%.

The early gate fits separate weighted ridge predictions of correctness uplift and full generated tokens for each action. It selects the model and thresholds using out-of-fold measurements. Its second-stage VERIFY supplies feedback when the arithmetic parser finds a complete equality. When the equality is unavailable, the path uses ordinary finalization. RESTART runs the original independent-solving prompt. In an original fallback, the first 32 tokens and the entire original path are charged.

At the 128-token checkpoint, 17 of the training prefixes have a parseable equality. All 17 equalities are valid. In one continuation draw per treatment, adding the arithmetic feedback turns three otherwise incorrect answers into correct answers, leaves eight correct and six incorrect, and loses no previously correct answer. The sample is small and the two finalization draws use separate seeds. A CPU-only replay that truncates at the first complete numeric box leaves the fixed early STOP accuracies unchanged and lowers the estimated 32-token STOP total from 313.97 to 307.88. That replay has no measured serving latency.

## Prospective test

The frozen gate is registered for 48 fresh GSM8K development questions with two seeds per question. The comparison includes original70 greedy, fixed early STOP and fixed advance-plus-VERIFY. The 80 reserved questions remain sealed.

| Prospective policy | Correct runs | Full tokens per run | Inference component seconds per run |
| --- | ---: | ---: | ---: |
| Original70 greedy | 72/96 | 633.63 | 15.17 |
| Learned early gate | 72/96 | 309.83 | 7.33 |
| Fixed early STOP | 72/96 | 301.56 | 7.13 |
| Fixed advance plus VERIFY when available | 78/96 | 365.97 | 8.68 |

The learned gate saves 51.10% generated tokens and 51.64% measured inference component time. The paired accuracy difference is 0.00 points, with a question-bootstrap interval of −8.33 to +8.33 points. The two seeds gain one correct answer and lose one, respectively. The learned gate chooses STOP 81 times and CONTINUE 15 times. It makes zero actual verifier calls. The fixed advance policy makes nine arithmetic checks. Its advantage includes both extra native reasoning and the feedback when available. The learned gate has 31.20% selected-action token WAPE.

- [Frozen early controller](../artifacts/stochastic-verify-early-v5/FROZEN.json)
- [Prospective registration](../research/stochastic_voc/verify-early-online-v5/REGISTRATION.json)
- [Prospective audit](../outputs/stochastic-verify-early-online-v5-shared-61324302/AUDIT.json)

## Shorter-checkpoint replication

Training compares native caps of 0, 8 and 16 tokens. The selected 0-token gate adds lexical cues for numeric quantities, totals, averages and rates. Its five-fold result is 69.70% and 268.75 tokens, which gains 1.55 points and saves 54.62% over the original training reference.

The independent 64-question panel yields 83/128 correct at 269.65 tokens for the frozen gate and 89/128 at 616.59 for the original. Output saving is 56.27% [51.44%, 60.62%]. Accuracy changes by −4.69 points [−14.06, +4.69]. The two seeds change by −12.50 and +3.13 points. The preregistered deterministic repair recovers two answers with identical generation and no newly incorrect answers, bringing the result to 85/128. The frozen gate predicts 261.30 tokens against 269.65 observed, with 28.17% selected-action WAPE.

On the ten 128-token prefixes with an available arithmetic equality, a same-seed comparison of checked and ordinary finalization yields one recovery and one harm. The complete advance policy yields 90/128 correct. Among the 42 aggregate-quantity cases, it recovers eight outcomes and loses two relative to fixed early STOP. In 46 other cases it recovers five and loses four. These subgroup counts describe the realized questions and seeds.

- [Shorter checkpoint audit](../outputs/stochastic-verify-shorter-online-v6-shared-61324302/AUDIT.json)
- [Deterministic arithmetic replay](../outputs/stochastic-verify-shorter-online-v6-shared-61324302/ARITHMETIC_REPAIR_AUDIT.json)

## Semantic feedback and distilled short solutions

The semantic bridge measures 1,536 branches across 256 archived training prefixes. It fits paired gains and costs for a short STOP and two semantic VERIFY checkpoints, alongside the archived original actions. The lowest-cost out-of-fold fit meeting the accuracy constraint gains 0.39 points and saves 2.18% generated tokens. It chooses independent RESTART on 121 of 256 states.

On a separate 48-question panel, a fixed 32-token native checkpoint with final-answer arithmetic replacement yields 57/96 correct at 312.03 generated tokens. The original yields 73/96 at 599.59 tokens. Three replacements rescue zero answers and introduce two errors. An exact equality check establishes the value of the expression. The question, the chosen expression, and the quantity in the answer can still be misaligned.

The first short-solver LoRA trains on 2,395 GSM8K questions and 956 additional examples with a deliberately faulty arithmetic step. It uses rank 16, alpha 32, three epochs and 315 optimizer updates on the pinned Qwen3-0.6B checkpoint. The teacher supplies concise correct calculations and a boxed final answer. At evaluation, a malformed answer or a false equality matching the reported answer triggers VERIFY. An independently sampled RESTART handles an invalid review.

| Frozen policy on 64 new questions × 2 seeds | Correct runs | Generated tokens per run |
| --- | ---: | ---: |
| Original70 greedy | 87/128 | 628.77 |
| Direct short solver | 47/128 | 99.54 |
| Conditional VERIFY | 49/128 | 121.86 |
| Always VERIFY | 51/128 | 208.02 |

Conditional VERIFY saves 80.62% of generated tokens with a 29.69-point accuracy decrease. Its 15 reviews rescue two answers, with zero harms in the targeted group. The policy executes two RESTARTs. The 80 reserved questions stay sealed.

- [Exact-arithmetic replay audit](../outputs/stochastic-verify-numeric-online-v8-shared-61324302/AUDIT.json)
- [Short-solver training registration](../research/stochastic_voc/verify-distill-train-v9/REGISTRATION.json)
- [Short-solver prospective audit](../outputs/stochastic-verify-distill-online-v9-shared-61324302/AUDIT.json)

## Native reasoning distillation

The V9 short solver's two independent samples agree on 24 of the 64 questions. Both answers are correct on 18 of those 24. Of 37 questions with two valid but different numeric answers, 11 have a correct candidate. Three questions have an invalid response in at least one sample. The agreement figures are descriptive and motivate using a separate reasoning attempt when the observed solutions disagree.

V10 reuses the 2,395 teacher questions, the 956 review examples, and the same rank-16 AdamW recipe. The two formats differ at the assistant boundary. V10 supervises the teacher's calculation inside the native thinking segment and the boxed answer after that segment. Each prospective request uses two independent short solves. It calls VERIFY when either answer is invalid, the numeric answers disagree, or arithmetic inspection detects an inconsistency. The reviewer receives both solutions. The grader reads the final answer after the policy has committed its choice. Every generated token from RESTART, VERIFY, and any original-policy fallback is charged.

The paired V10 comparison holds out 64 additional GSM8K questions and uses two seeds. It includes the frozen original policy, a single short solve, two solves with no review, and unconditional review. Static cost predictions use the mean training target length for each action. Review value is measured in corrections, errors introduced, and incremental output tokens by trigger.

- [Native LoRA training registration](../research/stochastic_voc/verify-native-train-v10/REGISTRATION.json)

The native-thinking adapter completes 315 updates over 3,343 usable examples in 856.94 seconds of training. Training submits 2,223,723 sequence tokens across the three epochs.

| Frozen policy on 64 new questions × 2 seeds | Correct runs | Generated tokens per run |
| --- | ---: | ---: |
| Original70 greedy | 86/128 | 604.45 |
| Native-thinking adapter, one solve | 66/128 | 94.74 |
| Two independent solves | 66/128 | 184.55 |
| Conditional VERIFY | 62/128 | 245.41 |
| Always VERIFY | 61/128 | 270.09 |

Conditional VERIFY reduces generated tokens by 59.40% [54.83%, 63.51%]. Accuracy decreases by 18.75 points [−28.91, −8.59]. Both seeds give the same point accuracy difference. The 80 disagreement checks rescue nine answers and harm thirteen. Three arithmetic-triggered checks give no change. Paid checks average 93.87 tokens against a 93.61-token prediction, with 28.67% per-call WAPE. In the observed action menu, a hindsight selector that sees every correctness label can choose 101 correct outcomes at 219.50 tokens per run. This bound separates available outcomes from the harder problem of learning a usable selector.

- [Native-thinking prospective audit](../outputs/stochastic-verify-native-online-v10-shared-61324302/AUDIT.json)
- [Hindsight action-menu bound](../outputs/stochastic-verify-native-online-v10-shared-61324302/ACTION_ORACLE_DIAGNOSTIC.json)

A development-only screen on those same V10 outcomes fits ridge estimates of gains and costs with question-grouped out-of-fold predictions. Its best observed policy within half the original token budget achieves 59.38% at 288.77 tokens, against 67.19% for the original. All estimates reuse the measured branch data.

Separate grouped cost calibration uses question length and lexical cues to estimate initial and restart lengths. For VERIFY it also includes the lengths of the two already-paid solutions. Ridge calibration reduces out-of-fold WAPE from 33.56% to 26.10% for the first attempt and from 28.67% to 19.23% for triggered review. These forecasts use the V10 cohort for development.

- [Grouped cost-calibration diagnostic](../outputs/stochastic-verify-native-online-v10-shared-61324302/COST_CALIBRATION_OOF.json)

## Executable plans with the frozen verifier

V11 extracts exact arithmetic from the same training split. An assignment sequence enters the training set only when the bounded interpreter reproduces the official teacher answer. The training registration contains 2,245 verified programs and 912 review examples. In review examples, two executable solutions disagree. Their order is seeded, and the incorrect candidates have deliberate numerical changes. The network still has to choose quantities that answer the question.

The adapter completes three epochs and 297 rank-16 updates over all 3,157 sequences in 823.63 seconds. Training processes 1,496,247 sequence tokens. The prospective hybrid generates two independent short programs and runs both through the interpreter. The first uses temperature 0.25. The second retains the original sampling settings and has a separate seed. Matching numeric outputs with actual arithmetic are accepted. Invalid, disagreeing, or trivial literal results are sent to the original base model for a semantic VERIFY at 128 reasoning tokens. A malformed verifier result invokes the frozen greedy fallback. The comparison also includes distilled program-based review, one or two short programs alone, and the strong verifier on every example. All used branches and fallback generations are charged.

- [Program distillation registration](../research/stochastic_voc/verify-program-train-v11/REGISTRATION.json)
- [Independent program and VERIFY registration](../research/stochastic_voc/verify-program-online-v11/REGISTRATION.json)

| Frozen policy on 64 new questions × 2 seeds | Correct runs | Generated tokens per run |
| --- | ---: | ---: |
| Original70 greedy | 100/128 | 563.69 |
| One executable program | 52/128 | 30.65 |
| Two independent executable programs | 52/128 | 61.85 |
| Conditional distilled program review | 57/128 | 79.69 |
| Conditional frozen-model VERIFY | 77/128 | 261.27 |
| Frozen-model VERIFY on every case | 86/128 | 406.91 |

The hybrid saves 53.65% output [44.42%, 62.07%] with an accuracy difference of
−17.97 points [−26.56, −9.38]. Among 67 disagreements the frozen verifier
rescues 26 runs and harms one. On 61 agreements it rescues 12 and harms three.
This is 0.98 net correct answers per thousand additional tokens on disagreement,
versus 0.48 on agreement. Agreement alone gives 44/61 correct. The targeted frozen
verifier averages 380.99 generated tokens against a 381.21-token advance estimate,
with 19.80% per-call WAPE.

The matched accuracy gain of VERIFY is 37.31 points on disagreements and
14.75 points on agreements. The difference is 22.56 points with a 95%
question-bootstrap interval of [4.35, 40.78]. The contrast in net correct
answers per thousand additional tokens is 0.50 with interval [−0.05, 1.07].

- [Program and VERIFY prospective audit](../outputs/stochastic-verify-program-online-v11-shared-61324302/AUDIT.json)
- [Disagreement and counterfactual routing diagnostic](../outputs/stochastic-verify-program-online-v11-shared-61324302/ACTION_DIAGNOSTIC.json)
- [Verification gain by disagreement](../outputs/stochastic-verify-program-online-v11-shared-61324302/VERIFY_EFFECT_HETEROGENEITY.json)

## Compact finalization from frozen reasoning

V12 trains the LoRA only on the continuation after the thinking boundary.
It uses 960 authentic Qwen3-0.6B prompts from 608 previously audited development
questions, with 64 or 128 tokens of actual native reasoning. The recipe adds
2,139 distinct GSM8K teacher questions with partial teacher computations as
context. The target is a complete compact calculation and boxed answer.
Previously used cohorts supply training states. A new 48-question paired
cohort is reserved for the prospective comparison of finalization strategies.

The base model supplies the initial reasoning in every deployment arm.
The learned finalizer reads the exact 128-token base prefix. Its uncertainty,
arithmetic inconsistency, or malformed output triggers a semantic check from
the same prefix. A malformed check triggers an independent model restart.
The evaluation compares compact and regular finalization on the same prefix,
plus a 64-token compact variant and the independent RESTART.

Training retains 3,081 sequences after length filtering, completes 291
updates and submits 2,164,803 sequence tokens in 822.99 seconds.
The compact-finalization prior is 94.07 tokens from the training targets.
The semantic-review prior is 255.38 additional tokens from 224 earlier
fixed 128-token paths.

- [Anchored finalization training registration](../research/stochastic_voc/verify-finalize-train-v12/REGISTRATION.json)
- [Independent finalization evaluation registration](../research/stochastic_voc/verify-finalize-online-v12/REGISTRATION.json)

| Frozen policy on 48 new questions × 2 seeds | Correct runs | Generated tokens per run |
| --- | ---: | ---: |
| Original70 greedy | 76/96 | 592.25 |
| Native finalization from a 128-token prefix | 70/96 | 354.80 |
| Compact finalization from the same prefix | 58/96 | 220.08 |
| Compact finalization with conditional VERIFY | 60/96 | 246.93 |
| Compact finalization from the corresponding 64-token prefix | 53/96 | 155.56 |
| Independent RESTART and compact finalization | 46/96 | 154.29 |

The gated path saves 58.31% [52.19%, 63.46%], with an accuracy change of
−16.67 points [−28.13, −6.25]. The two seed differences are −20.83 and
−12.50 points. On the identical native prefix, compact finalization reduces
full generation by 37.97% with an accuracy change of −12.50 points. Of the
38 incorrect compact responses, 33 contain parseable numeric answers and
five are malformed. The gated path corrects two outcomes in nine checks.
Full-path token forecasts average 246.02 against 246.93 observed, with
16.86% per-run WAPE.

- [Anchored finalization audit](../outputs/stochastic-verify-finalize-online-v12-shared-61324302/AUDIT.json)
- [Same-prefix contrasts and error breakdown](../outputs/stochastic-verify-finalize-online-v12-shared-61324302/PAIRED_MECHANISM_DIAGNOSTIC.json)

## Symbolic retrieval development screen

A CPU diagnostic fits equation templates on 512 body-disjoint SVAMP
development questions and screens acceptance thresholds on a separate
160. The causal inputs are problem text and quantities. A kernel template
predictor and nearest-neighbor vote propose a program for the bounded
interpreter. The proposed program is correct on 22 of 160 calibration
questions. Among thresholds accepting at least 20, the strongest observed
precision is 12/55. The 128 independent questions stay sealed. [SVAMP source](https://github.com/arkilpatel/SVAMP)

## Frozen decoding and partial adaptation

The V14 development screen uses 32 previously measured GSM8K question groups
and both archived seeds. It keeps the reasoning prefixes fixed and acquires
five new finalization alternatives. A reduced LoRA scale changes only the
adapter scaling coefficient. Low-temperature base finalization changes the
sampling temperature after the thinking boundary. All evidence here comes
from the development panel.

| V14 development arm | Correct runs | Complete generated tokens |
| --- | ---: | ---: |
| Archived original70 greedy | 56/64 | 544.67 |
| Original 128-token finalizer, temperature 0.20 | 47/64 | 323.16 |
| Original 64-token finalizer, temperature 0.20 | 53/64 | 281.00 |
| 128-token finalizer, half LoRA scale | 42/64 | 222.67 |
| 128-token finalizer, quarter LoRA scale | 43/64 | 242.84 |
| 64-token finalizer, half LoRA scale | 39/64 | 155.64 |

The 64-token frozen path is the most accurate new variant. It saves
48.41% [41.97%, 53.93%], with an accuracy change of −4.69 points
[−17.19, 7.81]. An independent transfer test locks a concise pre-solve prompt
and the 0.20 finalization temperature before using 48 new SVAMP questions.
The rule can perform semantic VERIFY for suspicious results and independently
RESTART an invalid answer. The frozen greedy control uses the original
template and sampling. SVAMP and GSM8K outcomes are reported separately.

- [V14 matched decoding screen](../outputs/stochastic-verify-mix-screen-v14-shared-61324302/AUDIT.json)
- [V15 prospective transfer registration](../research/stochastic_voc/verify-concise-transfer-v15/REGISTRATION.json)

| 48 independent SVAMP questions × 2 seeds | Correct runs | Generated tokens per run |
| --- | ---: | ---: |
| Frozen original70 greedy | 86/96 | 472.52 |
| Original prompt, native 64, final temperature 0.20 | 84/96 | 227.25 |
| Concise prompt with conditional VERIFY and RESTART | 72/96 | 130.20 |

The original prompt at 64 thinking tokens saves 51.91% [42.94%, 58.31%]
with an accuracy change of −2.08 points [−6.25, 2.08]. The concise
prompt triggers two model checks and three independent restarts. A
development replay of the original prompt's recorded answers identifies
two incorrect terminal equalities with checkable operands and one
explicitly verified numeric expression inside the answer box. Exact
verification restores those three responses at the same generated-token
count. Its retrospective 87/96 result motivates a prospectively locked test.

## Grounded arithmetic verification

V16 retains the original prompt, frozen weights, 64 thinking tokens, and
0.20 finalization temperature. The calculator verifies operands against
quantities in the question or prior valid equations. It can recompute a
terminal equality whose claimed right side equals the boxed answer, or
normalize a boxed expression with a matching verified equation. A malformed
response that remains unresolved triggers independent RESTART.

The cost model uses ridge regression on the earlier 96 paired SVAMP runs.
It predicts finalization length from question size and numeric and lexical
features before finalization. V16 keeps all 80 remaining disjoint question
groups and uses two new seeds. The GSM8K confirmation set stays sealed.

- [V15 prospective transfer audit](../outputs/stochastic-verify-concise-transfer-v15-shared-61324302/AUDIT.json)
- [V15 arithmetic development replay](../outputs/stochastic-verify-concise-transfer-v15-shared-61324302/TRACE_VERIFY_REPLAY.json)
- [V16 independent verification registration](../research/stochastic_voc/verify-proof-online-v16/REGISTRATION.json)

The V16 independent panel gives 137/160 at 233.52 generated tokens for
the verified path and 138/160 at 466.14 for original70 greedy. The point
estimates are −0.625 accuracy points [−5.625, 4.375] and 49.90% savings
[36.28%, 58.09%]. The two seed accuracy changes are +1.25 and −2.50 points.
The checker finds no terminal witness that calls for a change. The policy
makes one independent RESTART without changing correctness. Average
check time is 1.48 ms in the recorded evaluator. The fitted finalization
cost prediction has 52.22% WAPE, compared with 47.20% for the fixed
development mean.

- [V16 independent audit](../outputs/stochastic-verify-proof-online-v16-shared-61324302/AUDIT.json)

The dependency variant additionally traces earlier numeric equalities and
propagates unambiguous corrections through derived operands. This restores
two more development responses on the already scored V15 panel, both caused
by incorrect intermediate products. The terminal and dependency checks
share a frozen native solver. A further 80 previously unexposed SVAMP body
groups have their own registration and generation seeds.

- [Dependency verification development replay](../outputs/stochastic-verify-concise-transfer-v15-shared-61324302/DEPENDENCY_VERIFY_REPLAY.json)
- [Independent dependency-verification registration](../research/stochastic_voc/verify-chain-online-v17/REGISTRATION.json)

## Long-answer budgets and independent RESTART

A first-valid-box replay saves 4.35 tokens per run in V15 and 2.19 tokens
in V16, with the same correctness counts. The 95th percentile of ordinary
answer length is 281.25 tokens in V15 and 265.45 in V16. The maxima
are 1,576 and 2,465 tokens.

A separate replay caps the first answer at 384 tokens and uses the already
measured original path when the capped answer stays unresolved. The
replay charges the original path in full. On the V15 development panel
this gives +3.125 points and 52.06% savings. On V16 it gives +0.625 points
and 53.00% savings. These estimates use matched stored outcomes. The
prospective V18 test retains the 384-token cap and uses a separate seed
to actually restart from the frozen original70 policy.

The bounded cost predictor fits smoothed absolute error on the capped
lengths from 256 earlier paired runs and chooses its regularization
with question-grouped folds. The selected predictor has 32.02%
out-of-fold WAPE versus 33.61% for a fold-wise constant median. The
next 80 SVAMP body groups were selected and registered before collecting
new outcomes.

- [First-valid-box development replay](../outputs/stochastic-verify-proof-online-v16-shared-61324302/FIRST_BOX_DEVELOPMENT_REPLAY.json)
- [Output-cap development replay](../outputs/stochastic-verify-proof-online-v16-shared-61324302/FINAL_CAP_DEVELOPMENT_REPLAY.json)
- [Independent bounded-finalization registration](../research/stochastic_voc/verify-tail-online-v18/REGISTRATION.json)

## Quantized CPU diagnostic and grounded answer extensions

The original Panfeng instance stayed in provider scheduling for two boot
attempts. Both ended with the exact retained instance verified inactive,
with no model launch. During that wait, an additional 16 disjoint SVAMP
body groups went through a paired diagnostic on the official Qwen3-0.6B
Q8_0 checkpoint and llama.cpp b12240 on CPU. Both policies use the same
quantized runtime. The original70 baseline and the bounded policy generated
new answers with the registered seeds. The answer prompt token IDs match
the archived FP16 template. This diagnostic uses a different generation
engine and weight precision.

The bounded policy answers 30/32 correctly at 203.47 output tokens, versus
29/32 at 402.22 for original70. The point differences are +3.125 accuracy
points and 49.41% savings. The 95% question-bootstrap intervals are [0,
9.375] points and [36.33%, 58.44%] savings. Seed counts are 14 vs 15 and
16 vs 14. One independent RESTART rescues an invalid answer. The arithmetic
checker changes no answers. First-finalization WAPE is 26.58%.

The next development check also allows a standalone grounded arithmetic
expression in the answer box, or a named calculation with one explicit
formula and a matching final numeric claim. Across the two previously
scored panels, the added checks restore two more responses in V16 without
observed harm. At the 384-token cap, that panel's replay changes from
139/160 to 141/160 and from 53.00% to 53.65% savings relative to original70.
The pair of changes has no effect in V15. The replay uses the already
recorded original to model fallback and cannot establish restart quality.

Using the paid 64-token prefix improves capped finalization-cost forecasts
in grouped development cross-validation. Question-only WAPE is 32.02%,
question and prefix WAPE is 31.33%, and the constant median has 33.61% WAPE.
The features include numbers mentioned, answer cues, and checkpoint length.

- [CPU diagnostic audit](../work/p11-cpu-qwen/paired-svamp16/AUDIT.json)
- [Question-grouped paired intervals](../work/p11-cpu-qwen/paired-svamp16/PAIRED_INTERVALS.json)
- [Grounded-check development replay](../work/p11-cpu-qwen/GROUNDED_DEVELOPMENT_REPLAY.json)
- [Prefix cost grouped development comparison](../work/p11-cpu-qwen/PREFIX_COST_DEVELOPMENT.json)

## V18 prospective FP16 result

The frozen 384-token policy was evaluated with independent decoding on 80
new SVAMP body groups and two registered seeds. It answers 141/160 correctly
at 238.97 complete generated tokens against original70 greedy at 137/160
and 509.01. The paired estimate is **+2.50 percentage points and 53.05%
savings**, with question-bootstrap intervals of [−2.50, +7.50] points and
[44.64%, 60.08%] savings. Seed 90203 ties 70/80 at 53.61% savings. Seed
90217 improves 71/80 vs 67/80 at 52.50% savings.

The bounded base path answers 134/160 at 204.49 tokens. VERIFY restores
three grounded arithmetic answers with zero extra generated tokens and no
observed harms, bringing the bounded path to 137/160. Each of six RESTART
actions follows the 384-token cap with a malformed answer. Four extra
answers are correct, and the fresh attempts consume 5,516 tokens in total.
The first-answer cost forecast averages 130.94 tokens against 140.49
observed. Its WAPE is 31.18% compared with 33.68% for the fixed development
median. The shared GPU was inactivated after retrieval and the disk retained.

- [V18 independent audit](../outputs/stochastic-verify-tail-online-v18-shared-61324302/AUDIT.json)
- [Per-seed and action diagnostics](../outputs/stochastic-verify-tail-online-v18-shared-61324302/ACTION_DIAGNOSTICS.json)
- [Verified inactive receipt](../outputs/stochastic-verify-tail-online-v18-shared-61324302/UI_INACTIVE.json)

## V19 second independent FP16 panel

The next registered policy retains the cap and restart path, and accepts
standalone grounded boxed arithmetic or a repeated named equality when
explicit constraints are met. It runs on a new 24-question SVAMP panel with
seeds 91309 and 91331. Each seed answers 21/24 against original70's 19/24.
The complete policy answers 42/48 against 38/48, **+8.33 points**, and
reduces full generated tokens from 496.71 to 223.19, **55.07% savings**.
Paired question-bootstrap intervals are [0, 18.75] points and [47.80%,
61.38%] savings. Individual savings are 56.81% and 53.49%.

VERIFY rescues three outcomes without adding model-generated tokens. Two
repairs propagate corrected dependencies and one normalizes an expression.
The two new proof forms have no additional triggers on this panel. One
independent RESTART follows a capped, malformed answer and adds 764 tokens
without changing correctness. The forecast averages 128.76 tokens against
143.27 observed, with 29.99% per-call WAPE versus 32.18% for the development
median. The GPU stopped after verified retrieval and remains allocated as a
retained instance with its disk.

- [V19 independent audit](../outputs/stochastic-verify-grounded-online-v19-shared-61324302/AUDIT.json)
- [V19 seed and action diagnostic](../outputs/stochastic-verify-grounded-online-v19-shared-61324302/ACTION_DIAGNOSTICS.json)
- [V19 verified inactive receipt](../outputs/stochastic-verify-grounded-online-v19-shared-61324302/UI_INACTIVE.json)
