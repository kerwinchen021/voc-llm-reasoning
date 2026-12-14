# Counterfactual Action-Value Learning for Inference Cost–Accuracy Trade-offs

Working manuscript, 2026-11-10. Authors: Wenhe Ma, Panfeng Jiang, Zhuowei Chen.
The final main empirical structure is fixed as [three controlled resource
experiments](THREE_RESOURCE_EXPERIMENTS.md): equal accuracy, equal money/time
budgets, and jointly varying both resources. The sections below preserve
historical audited studies and their negative results. The first batch-aware independent round is complete; the next six-action round is
currently collecting training data on a protected Singapore L4.
[Current methods and evidence boundaries](JOINT_VOC_V2_METHODS.md) describe the new
Fixed512-reference, real-dollar/time controller. The method sections below are
historical implementations, not the specification of that new controller;
no new-round improvement is claimed before its independent evaluation.

Audited single-backbone studies include the original50-question four-action
endpoint and a separately registered150-question budget-allocation endpoint
with50 supplementary questions. A separate physical resource development study
completed24 shared questions across42 configurations and three backbones.
This is a working manuscript without a general-superiority claim.

## Abstract draft

Reasoning agents must decide whether another computation is worth its inference
cost. We study a lightweight controller for a frozen language model with four
available computations: finalize, continue, verify an executable arithmetic
claim, and restart. Controlled forks from identical token prefixes provide
paired estimates of each action's correctness and generated-token cost. The
controller learns separate correctness-gain and cost-increment heads relative
to finalization, then combines them at deployment under a computation price.
We compare frozen policies with fixed actions, learned confidence stopping,
same-data value regression, and a single-call LLM self-assessment baseline.
Evaluation measures complete per-question inference costs, including the shared
prefix and controller overhead. We report accuracy–cost frontiers, accuracy
differences at matched budgets, and minimum costs at predeclared accuracy
targets. In the primary 50-question evaluation, the prespecified λ=.1 policy
achieves 61% accuracy with 1008.09 generated tokens per query, versus 66% and
977.93 for Continue. Its paired token-utility difference from the same-data
Legacy controller is −.09091 (95% question-bootstrap interval −.17879 to
−.01184). A supplementary pooled 150-question analysis gives a small positive
same-budget gap at λ=0 (+.67 percentage points, interval −4.67 to +3.59), while
λ=.1 remains below the reference frontier. The experiment does not establish
a reliable frontier improvement; it identifies weak action ranking and sparse
verification correction opportunities as priorities for further work.

A separately registered budget-allocation study adds four independently
executed continuation allowances and a matched-data budget-blind ablation.
On150 new primary questions, VoCλ=.1 achieves71.33%/1155.07 full tokens versus
Fixed512 at71.00%/918.48. The paired utility difference is−.01977
(95% interval−.04573 to+.00643); greater measured savings relative to long
reasoning do not establish superiority at matched quality or cost. A frozen
full-budget-selection secondary model and two training-only anchored
refinements also fail to establish an improved primary frontier.

A separate measured T4 service study spans three backbones, four reasoning
allowances and three batch sizes. On24 development questions, the full-budget
controller atbatch8 uses15.30% fewer generated tokens than long reasoning,
but25.48% more allocated GPU dollars and has4.17pp lower sample accuracy.
Atbatch1 it instead matches19/24 and saves16.04% GPU cost/time. The dependence
on service configuration motivates learning measured resource costs; these
small-sample observations do not establish that such an improved controller
has been trained or independently validated.

## 1. Research question and relation to prior work

The question is whether paired, action-specific value estimates improve
computation allocation for a fixed solver after all deployment overhead is
counted. A cost–accuracy plot alone is not a research contribution.

| Prior work | Relevant contribution | Difference to test here |
| --- | --- | --- |
| [Knowing When to Quit](https://arxiv.org/html/2604.18419v5) | Estimates continuation value and uses it for dynamic abstention. Its selective-accuracy objective explicitly concerns compute and information. | Our Stop action still produces an answer. We measure correctness across all questions, rather than conditional accuracy after excluding abstentions. We also compare distinct nonterminal actions. |
| [CoT2-Meta](https://arxiv.org/html/2603.28135v1) | Uses process evaluation and metacognitive search with expansion, pruning, repair, stopping and fallback under shared compute accounting. | We freeze the solver and learn a small controller from offline paired interventions. The current single-call SelfAssess baseline is not a reproduction of this tree-search method. |
| [CaRT](https://arxiv.org/abs/2510.08517) | Fine-tunes LLM termination behavior using counterfactual trajectory pairs and verbal explanations; studies both efficiency and task success. | Our paired samples fork from the exact same prefix and supervise separate action-value heads without fine-tuning the base LLM. Whether this distinction yields a useful advantage needs experiments. |
| [SURE-Act](https://arxiv.org/html/2610.24194v1) | Counterfactual environment branches train a frozen-agent controller using outcome regression and within-checkpoint ranking. | This is a close methodological precedent; a different numerical-reasoning action set alone is insufficient novelty. |
| [MetaCtrl](https://arxiv.org/abs/2609.37304) | Reinforcement learning trains a controller to regulate a frozen reasoner sequentially. | Our present offline, single-decision regressors need evidence of a concrete efficiency advantage. |
| [Conformal Thinking](https://arxiv.org/abs/2602.03814) | Uses validation-based risk control for compute-efficient stopping. | Our empirical risk penalty is not a comparable formal guarantee. |

The promising claim, if supported, is improved allocation with a small trained
controller under a measured deployment budget. Comparing raw accuracy against
published numbers from different models and protocols would not establish it.
The [related-work audit](RELATED_WORK_AUDIT.md) also motivates question-only
and within-problem controls from a [recent difficulty-confound study](https://arxiv.org/abs/2609.03436).
Those controls are future experiments, not already implemented baselines.

## 2. Controlled one-decision problem

A state `s` contains the problem, exact prompt and reasoning token IDs, visible
reasoning text, remaining budget and sampling seed. The frozen model generates
a checkpoint before the controller chooses an eligible action:

- **Stop:** end the reasoning phase and generate a complete final answer.
- **Continue:** allow up to 512 additional reasoning tokens, then finalize.
- **Verify:** execute a bounded arithmetic equality check when eligible, append
  its feedback, allow up to 512 reasoning tokens, then finalize.
- **Restart:** construct the declared alternative-strategy prompt, allow up to
  512 reasoning tokens, then finalize.

Final answers have a 4096-token allowance and are not instructed to be short.
All four actions use the same final-answer grading rule. A failed or incomplete
run cannot silently disappear from the reported denominator.

The estimand is the value of **one intervention followed by the specified
finalization policy**, not the optimal value of an arbitrary future reasoning
agent:

`Qλ(s,a; πfinal) = E[Y(a) − λ Taction(a)/1024 | s, do(a), πfinal]`.

Here `Y` is final-answer correctness. We execute every eligible action from the
same saved prefix, with repeated seeds paired across actions. The resulting
means are noisy Monte Carlo targets, not exact ground-truth action values.
Pairing can reduce difference variance when outcomes covary positively; the
shared seed alone does not guarantee a variance reduction.
The [training-only noise diagnostic](GAIN_TRAINING_DIAGNOSTICS.md), completed
before test unblinding, estimates paired/independent utility-contrast variance
ratios of 1.047 for Continue, .931 for Restart and approximately 1.000 for
Verify. These noisy four-repeat estimates are descriptive, not significance
tests or a general variance-reduction guarantee.

Our current experiment has one checkpoint and one remaining budget. It is a
contextual action-selection study. Multi-step and genuinely budget-adaptive
claims require additional experiments.

## 3. Separate gain and cost estimation

For Stop, fit absolute correctness probability and expected action tokens.
For each other action, fit its difference from Stop:

`Δp_a(s) = E[Y(a) − Y(Stop) | s]`

`Δt_a(s) = E[(Taction(a) − Taction(Stop))/1024 | s]`.

Weighted ridge regression uses only fit questions; repeat count `n` gives weight
`n/(n+2)`. Separate heads let a computation price change the decision without
refitting all value functions. The shared checkpoint cost is constant across
actions at a given state and cancels from their utility differences. We still
charge it once per deployment query when reporting the frontier.

The count-feature option uses the existing causal prefix features. The text
option adds visible structural markers and at most 512 unigram/bigram TF-IDF
features. Vocabulary, IDF and normalization are fit only on training questions.
Neither gold answers nor future action outcomes enter the state features;
verification truth is not evaluated as an input feature before deciding to pay
for Verify.

Model, regularization, empirical risk coefficient and fallback choices use a
separate calibration partition. A candidate must improve predicted utility
over the calibrated fixed-rule fallback after its empirical risk penalty.
These residual widths are an engineering conservatism mechanism, not a formal
population calibration or noninferiority guarantee. Hyperparameter selection
on a small calibration set may itself overfit.

## 4. Experimental design

The complete pre-outcome specification is in
[GAIN_STUDY_PROTOCOL.md](GAIN_STUDY_PROTOCOL.md). It fixes the Qwen3-0.6B and GSM8K
revisions, versioned numeric grading, cohort exclusions, sampling, model grids,
baseline families, primary λ=.1, runtime-driven scale rule and statistics.
The source and protocol were pushed before this round's training labels.

Training uses fit/calibration questions from the official GSM8K training split.
Fresh test questions come from the official test split and exclude all earlier
project evaluation questions. Training batch-context timings are not used as
solo inference latency. Test generation is sequential with prefix caching off.
All policy actions are saved before generating any action outcomes for that
test question. Frozen model/config hashes and test size are recorded first.

The original runtime rule selected a 50-question primary endpoint. A separately
documented amendment, registered after primary generation began but before any
test scores were inspected, permits a supplementary unused cohort only when
its fixed runtime rule fits the remaining same compute allowance. The original
primary result remains separate; any pooled result is explicitly supplementary.

| Control | Purpose |
| --- | --- |
| Four fixed action rules | Determine whether state-dependent allocation helps at all |
| Learned confidence stopping | Compare action-value selection with a simpler success predictor |
| LegacyNewData | Isolate method changes from additional training data |
| Frozen old 20-question controller | Describe transfer of the prior artifact; not the main method control |
| Single-call SelfAssess | Charge explicit LLM control overhead; do not claim full metacognitive-search reproduction |

## 5. Cost and statistical analysis

Primary horizontal axis: complete generated tokens per query, including the
checkpoint, selected action and any controller-generated tokens. The second
view uses measured solo solver time, including eligibility, tools and the full
controller call. Input tokens and tool counts are retained separately. Neither
axis is training cost or the total cost of collecting every counterfactual
fork. Model loading, idle provisioning, failed attempts and cloud billing are
reported as separate experiment expenses.

Budget matching concerns mean per-query cost, not a per-query maximum or a
tail-latency guarantee.

We retain all frozen λ points, including dominated and negative points. Lines
represent input-independent mixtures of actual measured policies, not smoothed
unobserved policy performance. We show three complementary views:

1. Accuracy against inference cost, including every baseline family.
2. Candidate accuracy minus the pooled all-baseline mixture envelope at the
   candidate's measured budget, with zero as the reference.
3. Minimum cost at the predeclared 60%, 70% and 80% accuracy targets. Unreachable
   targets are N/A.

We first average repeated outcomes within each question, then jointly
bootstrap questions 20,000 times with seed 42. Pointwise intervals are not
simultaneous guarantees. Mixture weights and frontiers are estimated from
the observed test sample, so their gaps are exploratory diagnostics; the
resulting weights were not a preselected online deployment policy. If any
bootstrap sample lacks a feasible reference, we suppress that interval and
report its feasibility fraction instead of dropping failed draws.

The prespecified primary comparisons use λ=.1 and the same-data Legacy,
confidence, SelfAssess and Continue controls. Utility is correctness minus
`.1 × full_generated_tokens/1024`. Training label acquisition and CPU fitting
are reported separately. Any amortization scenario must state its assumptions
and cannot convert a quality loss into a claim of equal-quality savings.

## 6. Audited results

All 1292 training and 978 test action labels reproduce against the pinned
official gold. The 2850 saved lightweight-controller choices reproduce from
the frozen artifacts. Both cohorts remained outcome-blind until their
secondary choices were pushed in commit `fc313e8`; original raw files remain
unchanged. Full tables, uncertainty, raw data and figures are linked from the
[results report](GAIN_STUDY_RESULTS.md) and [archive](../artifacts/gain-study-20261109/).

| Cohort | Policy | Accuracy | Generated tokens/query | Solo seconds/query |
| --- | --- | ---: | ---: | ---: |
| Primary 50 | GainCost λ=.1 | 61.00% | 1008.09 | 23.02 |
| Primary 50 | Continue | 66.00% | 977.93 | 22.30 |
| Primary 50 | Legacy, same data, λ=.1 | 65.00% | 486.75 | 11.11 |
| Supplementary pooled 150 | GainCost λ=.1 | 67.00% | 1005.54 | 22.47 |
| Supplementary pooled 150 | Continue | 68.33% | 933.42 | 20.86 |
| Supplementary pooled 150 | GainCost λ=0 | 69.00% | 962.80 | 21.53 |

The primary same-budget gap to all baseline mixtures is −6.00 pp (exploratory
95% interval −15.00 to −.89). For the pooled λ=.1 point it is −1.33 pp
(−6.33 to +1.36). The small pooled λ=0 gap +.67 pp (−4.67 to +3.59) does not
establish an advantage and cannot replace the prespecified primary comparison.
At the 60% quality target, minimum generated-token costs are identical. The
primary and pooled cohorts do not reach the 70% or 80% targets. The separate
100-question supplementary cohort has a 7.31% sample-estimated saving at 70%,
but only 62.005% of joint bootstrap draws are feasible; its savings interval
is suppressed under the registered rule.

The main controller selects Restart on 120/150 pooled questions. Its saved
within-prefix ranking accuracy is 49.02% in the primary cohort and 53.17% in
the supplementary cohort. These noisy action-target diagnostics suggest that
allocation generalization, rather than the cost of a small CPU controller
alone, is a bottleneck. The empirical relative-width coverages are 73.7% and
74.2%; these are neither absolute-Q coverage nor population guarantees.

Verification is eligible on 39 test prefixes, but only one contains a false
checked equality. Continue and Verify both succeed on that prefix in both
repeats. On the 38 true-equality prefixes they succeed in 55/76 and 54/76
rollouts, respectively. No correction advantage is established. CountsOnly
and NoVerify supplementary sealed replays give pooled accuracies of 66.00%
and 68.33%, versus 67.00% for the original; their utility intervals cross
zero. Local ablation CPU times are excluded from VM latency comparisons.

We retain 21 invalid test answers and all three answer-length truncations.
All 150 SelfAssess outputs are valid, with 408 extra generated control tokens
and mean complete control-call time .0785 seconds. Training collection uses
707278 generated tokens and 3307.69 acquisition seconds; the complete
18-model fitting suite uses 25.98 CPU seconds. Allocated GPU time, including
failed attempts and provisioning, is 18391 rounded seconds and is not a
per-query inference cost or a final dollar invoice.

The same-repeat sampled oracle is optimistic. Leave-one-repeat-out selection
and scoring yields smaller descriptive gaps but is neither a deployable
oracle nor a guaranteed upper bound. All further method changes require fresh
confirmation data; the already unblinded 150 questions are not a new blind test.

## 7. Remaining evidence before a publication claim

Add held-out replication, more than one backbone, MATH-500 with a fixed grader,
actual multi-budget/multi-step evaluation, stronger matched-compute search
baselines, and the remaining counterfactual-supervision/budget-awareness
ablations. The current NoVerify replay alone does not complete this evidence.
Add question-only and within-problem controls to separate difficulty routing
from prefix-specific information, and stabilize calibration-driven selection.
Choose these follow-ups from an explicit hypothesis rather than by repeatedly
optimizing the already observed test set. The current project study provides
an auditable starting point; it does not yet establish general superiority.


## Separately registered post-study development refinement

After the original 150 outcomes had been unblinded, we registered a new training-only
procedure and 100 fresh official training questions before generating their labels.
The additional collection produced 1,312 rollouts; the combined 200-question pool
contains 2,604 rollouts. We fit a fixed-Continue-fallback controller with five outer
question folds and four inner folds, selecting shared heads and price-independent
empirical success penalties. All six deployment prices share their encoder/heads.

Outer-CV points at λ=.2/.4/.8 save 11.69%/23.60%/31.66% full generated tokens versus
Continue, with 2/2.75/4.5 percentage-point accuracy losses. These are development
results, not a new independent test. The registered primary λ=.1 point reaches
80.125% / 843.42 tokens versus 81.125% / 880.34 for Continue, a 4.19% token saving and
1 pp loss. Its same-budget gap versus four fixed-rule mixtures is −.476 pp.
It fails the predeclared engineering spending gate; no further test was run.
At that stage the50 remaining bank questions were unused; the original endpoints are retained.
The separate budget-allocation pilot below subsequently uses their first20.
Small positive development gaps at λ=.05/.4 do not establish superiority.

All 2,604 official training grades, six final models and 1,200 outer-fold choices
reproduce onCPU. New actual T4 allocation was 3345.214 seconds, including startup,
idle and shutdown. The combined conservative planning envelope is USD18.04,
not an invoice. See the [refinement report](CROSSFIT_REFINEMENT_RESULTS.md),
[training-CV figure and CSV](../artifacts/crossfit-refinement-20261109/development-analysis/),
and [CPU reproduction](CROSSFIT_REFINEMENT_REPRODUCIBILITY.md).


## Separately registered actual-budget intervention study

The user then authorized a distinct focused follow-up. At an identical256-token
prefix, independently execute extra reasoning allowances0,128,512,1536, keeping
the full-solution prompt and4096-token final-answer allowance unchanged. A naturally
finished reasoning prefix permits onlyStop. The remaining total allowance5632 is
constant; candidate continuation allowance is a separate causal model input.
Neither early truncation of a saved longer rollout nor shorter final-answer
instructions substitutes for an intervention.

For each candidatebudgetb, learn correctness and token differences relative to
Stop. Share ridge heads across the state encoding and budget features: normalized
linear/log budget, numerical-state interactions and budget indicators. Equal
question weight is divided across the question's nonzero-budget labels. Reuse
only the observed0/512 outcomes from the previous200 training questions; no
unobserved intermediate budgets are imputed. Counts/text encoders are fitted
inside question-grouped5-fold training selection, with ridge10/100/1000 and
empirical risk0/.1/.25. Selection compares onlyStop/512 at price.1 for every
question, so new questions with more labels have no extra choice during CV.
This selection CV is not an unbiased new nested-CV confirmation.

A20-question fresh training pilot produces a220-question controller and20-question
held-out pilotA. Before anyA test scores were inspected, a separately registered
expandedB adds100 fresh train items, refits320 questions, and freezes a new200-
question test bank excluding every previous cohort and the entire original bank.
A matched-data budget-blind ablation removes the budget inputs/interactions,
using the same labels and independently selected training-CV grid. It predicts
the same nonzero-budget value within a state and can chooseStop or the largest
allowed continuation. Confidence stopping uses the frozen prefix-success head
and training-selected threshold. These are controllers of one frozen solver,
not distinctLLMs or faithful reproductions of published search systems.

All6 deployment prices share each model's heads. A has32 frozen policy points;
B adds24 budget-blind points for56 in total. The primary remains VoCcap1536λ.1
paired token utility versusFixed512, withFixed1536, budget-blind and confidence
as additional references. Test size is selected by elapsed-time metadata and
remaining protected runtime before generation, never by correctness. Policies
choose before outcomes. Model/plan and saved-choice hashes are pushed before
unblinding. Repeats are averaged within question, then paired20000-draw
bootstrap intervals and all four fixed-rule mixtures are reported. Solo latency
includes the prefix, complete action/finalizer and measured controllerCPU time.
A/B are kept separate; their results do not replace the earlier primary endpoint.

The experimental scope is one-decisionStop/Continue budget allocation. It adds
actual multiple-budget evidence and a focused budget-awareness ablation, while
full four-action multi-step control, counterfactual-supervision ablation, broader
models/benchmarks and reliable calibration remain outstanding. Audited B/C
results are reported below, retaining the original primary endpoints.


## Audited budget-allocation results and controlled resource comparisons

All original150 questions and1200 paired budget interventions were recovered
without changing complete record bytes, solver settings or seeds after a
provider Spot preemption and a transport interruption. The registered tail50
adds400 interventions with identical models. Complete original and secondary
choices were pushed in c723f53 before anyB/C correctness inspection.
All21,600 choices, official grades and numerical fits reproduce.

| B150 primary cohort | Accuracy | Full generated tokens | Solo seconds |
| --- | ---: | ---: | ---: |
| Fixed512 | 71.00% | 918.48 | 20.139 |
| Fixed1536 | 72.67% | 1341.02 | 29.365 |
| OriginalVoCλ=.1 | 71.33% | 1155.07 | 25.312 |
| Full-budget-selectionVoCλ=.1, secondary | 69.00% | 1048.18 | 22.970 |

OriginalVoC's+.33pp difference from Fixed512 has a paired95% interval
−2.33 to+3.00, while tokens rise by236.59 (162.60 to311.20). Its same-token
accuracy gap to the complete measured-baseline mixture envelope is−1.042pp
(−2.843 to+.398). At70% target accuracy its estimated token saving against
that envelope is−1.44%; an unconditional interval is suppressed because some
resamples cannot reach the target. D's corresponding gap is−2.762pp
(−6.020 to−.214), with−9.84% equal-quality token saving. These descriptive
frontiers do not replace the registered utility comparison or support a win.

The original150 primary is retained separately. Tail50 gives originalVoC73%
versus Fixed51268%, and pooled200 gives71.75% versus70.25%, but neither
can replace the primary endpoint. Runtime-conditioned supplementation may
correlate with outcomes, so its intervals have no adaptive-stopping guarantee.
Two128/512/1536 action-value calibrations and optimistic versus leave-one-repeat
out oracles remain descriptive; the latter's utility difference from original
VoC is+.01364 with interval−.03147 to+.05906 onB150.

After these results, we tested two training-only refinements: a Fixed512
fallback with the shared heads, and independent gain/cost heads per budget.
Five outer question folds, with four inner selection folds and old200 fit-only,
were applied to the new120 training questions. Both increase observed outer
accuracy by.83pp but require8.07–12.16% more incremental tokens. Both fail the
predefined development gate, so no additional GPU confirmation is launched.
This is B/C-informed development, not an independent result or retunedB/C score.

The user's three efficiency views are minimum resources at fixed accuracy,
maximum accuracy at fixed resources, and joint GPU-dollar/mean-latency budget
surfaces. The separate frozen resource benchmark measures actual closed-batch
service configurations on a fresh training-split development cohort across
0.6B/1.7B and conditional4B, reasoning allowance and batch size. Its sample-size
and model-inclusion rules use only elapsed time. Monetary conversion uses
verified regional Spot rates, not the experiment's conservative runtime guard
or promotion-adjusted balances. All six runs completed:24 shared questions,
42 configurations,1008 requests and462 batches, with no runtime errors.
Complete causal choices were pushed inf7bc358 before opening outcomes; grades,
choices, source hashes, tokens/calls and timings all reproduce. Prefix
agreement is diagnosed and all differing prefixes are retained.

The measured resource figures include equal-quality requirements, equal-money
or equal-time accuracy, and joint-cap accuracy surfaces, with matched-backbone
and all-backbone baseline sets. Blue tokens–accuracy budget envelopes and red
sample-optimal peaks are expected input-independent mixtures of measured
configurations. They assume warm separate model pools and zero model-switch
loading/idle overhead; actual VoC markers remain separate. No preference-loss
curve, desired U shape, parametric scaling law or universal advantage is fitted.

For a concrete money/time exchange, Qwen3-4B Fixed128 atbatch4 andbatch8 both
answer24/24 correctly. GPU expense falls fromUSD.54115 to.31064 per1000 queries
(42.60% lower), while mean latency rises from36.601 to42.020 seconds
(14.81% higher). A24/24 outcome has a pointwise Wilson95% interval86.20–100%,
not demonstrated100% population accuracy. One seed and only threebatch8 blocks
are insufficient for precise cost/time intervals. The current0.6B VoC variants
remain below the strong all-backbone envelope, and B150 remains the primary
independent result. Physical E measurements coverlambda.1 only, not a complete
physical-cost price sweep or a reproduction of the proposal papers.

The E session includes15644.258 allocated seconds. At the common regional
reference rate its GPU/CPU/RAM estimate isUSD1.35975 before credits/taxes,
excluding disk/network. All GPU VMs are stopped; conservative cumulative
planning occupancy including reserves isUSD31.55333 under the latestUSD45
limit. These are not the invoice or verified credit balance.

[Full B/C results and data](BUDGET_LARGE_RESULTS.md),
[reproduction](BUDGET_LARGE_REPRODUCIBILITY.md),
[anchored development](ANCHOR_REFINEMENT_RESULTS.md) and
[three-view definitions](INFERENCE_EFFICIENCY_EXPERIMENTS.md).


[Measured resource findings and figures](MEASURED_COST_LATENCY_RESULTS.md) ·
[Physical-resource reproduction](MEASURED_COST_LATENCY_REPRODUCIBILITY.md).
Future work should learn and independently validate batch/context-aware
resource predictions rather than treat token savings as guaranteed GPU-dollar
savings. Such a change must preserve same-prefix paired supervision, strong
fixed-budget and accuracy-only/token-only baselines, complete overhead and
fresh held-out evaluation. It is a testable next hypothesis, not a result.
