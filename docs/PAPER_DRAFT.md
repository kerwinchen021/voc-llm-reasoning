# Counterfactual Action-Value Learning for Inference Cost–Accuracy Trade-offs

Working manuscript, 2026-11-09. Authors: Wenhe Ma, Panfeng Jiang, Zhuowei Chen.
This is a methods draft. The current independent study is running; its results,
effect sizes and conclusions must be filled from the audited frozen experiment.
No superiority or publication outcome is assumed.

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
targets. **Results pending:** the held-out evaluation determines whether the
learned allocation improves the measured frontier.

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

## 6. Results to populate after audit

Use only the completed archived comparison and its input hashes. Report all
policy means, the primary paired utility interval, the same-budget gap and
its interval, equal-quality feasibility and savings, and the measured-latency
view. Report truncations, invalid outputs, SelfAssess fallback rate, Verify
eligibility and outcomes separately for true and false claims.

Calibration diagnostics use saved predictions only. The GainCost risk width
describes a relative advantage, so coverage must compare relative residuals;
it cannot be presented as absolute-Q coverage. A sampled oracle using the same
rollouts for choosing and scoring is optimistic. A separate leave-one-repeat-
out diagnostic selects using other repeats and scores on the omitted repeat;
it is not a deployable oracle or a guaranteed upper bound. Keep negative gaps.

If the frontier does not improve reliably, state that result and diagnose
whether action values are hard to predict, useful alternative actions are
rare, controller cost offsets gains, or the dataset is too small to distinguish
them. Further model changes require another untouched evaluation set.

## 7. Remaining evidence before a publication claim

Add held-out replication, more than one backbone, MATH-500 with a fixed grader,
actual multi-budget/multi-step evaluation, stronger matched-compute search
baselines, and the proposal's verification/counterfactual/budget ablations.
Choose these follow-ups from an explicit hypothesis rather than by repeatedly
optimizing the already observed test set. The current project study provides
an auditable starting point; it does not yet establish general superiority.
