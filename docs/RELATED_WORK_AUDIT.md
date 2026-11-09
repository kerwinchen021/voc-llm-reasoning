# Publication positioning audit — 2026-11-09

This update was written while the supplementary study was running, before
inspecting either cohort's action outcomes. It changes no frozen policies,
sampling rules or endpoints. It is a targeted review of primary papers, not
an exhaustive literature survey. A paper-specific difference is a hypothesis
to investigate, not proof of novelty or superiority.

## Closely related recent work

**SURE-Act is a close methodological precedent.** It branches environment
checkpoints across legal meta-actions under a frozen agent, predicts success,
interaction cost and critical errors, and combines regression with
within-checkpoint ranking. Its actions concern tool interaction and escalation;
our current actions concern numerical reasoning. That task difference alone
does not establish a new learning principle. Its appendix also discusses
baseline-relative targets and repeated-rollout uncertainty, so neither should
be advertised here as an unqualified first. See [Agents' Last Doubt, methods
and appendix](https://arxiv.org/html/2610.24194v1).

**MetaCtrl already studies a lightweight controller for a frozen reasoner.**
It uses reinforcement learning to select continuation, simplification,
skipping or conclusion through a trajectory. Our current experiment instead
fits offline action gain/cost regressors at a single checkpoint. We should
test a concrete advantage such as label efficiency or measured control cost;
the phrase "frozen reasoner plus controller" is insufficient. See
[MetaCtrl](https://arxiv.org/abs/2609.37304).

**Budget and difficulty can confound reasoning-state claims.** A recent
restart-controlled study argues that early predictive signals can largely
reflect question difficulty. Its question-only and matched-budget controls
motivate a stronger future test here: multiple prefixes from the same problem,
with question-only and prefix-aware controllers trained and evaluated on the
same splits. The current CountsOnly variant is not a question-only control.
This implication is our inference from [It's the Problem, Not the Path](https://arxiv.org/abs/2609.03436).

**Risk-controlled stopping has a stronger statistical objective than our
empirical residual penalty.** Conformal Thinking selects stopping mechanisms
using validation data and a target risk. Our present residual widths and
small calibration set do not establish such a guarantee. A future comparison
must align what counts as an error and how final answers/abstentions are
scored. See [Conformal Thinking](https://arxiv.org/abs/2602.03814).

The original proposal's [Knowing When to Quit](https://arxiv.org/html/2604.18419v5)
and [CoT2-Meta](https://arxiv.org/html/2603.28135v1), and the related
[CaRT](https://arxiv.org/abs/2510.08517), remain relevant. They already consider
computation, information acquisition or efficient termination. We cannot
describe previous work collectively as optimizing accuracy alone.

## What the current experiment can establish

The defensible immediate deliverable is an auditable study of conditional
computation allocation on one frozen small solver: exact-prefix paired
sampling, separate gain/cost heads, matched-data controls, full overhead and
uncertainty-aware frontier reporting. Whether this improves the measured
frontier remains an empirical question until the sealed outcomes are audited.
There are no published-method reproductions of SURE-Act or MetaCtrl in the
current 24 policy points. The SelfAssess control is a single controller call,
not a reproduction of a multi-step search method.

Do not compare our raw GSM8K percentage with numbers from different backbones,
question sets, output limits or graders. Such a table would not demonstrate
that our method dominates the published system. Keep the original 50-question
endpoint separate from the supplementary 100 and pooled 150.

## Follow-ups to prioritize after the frozen result

1. **Measure available opportunity.** Examine action disagreement and held-out
   outcomes, with the optimistic sampled oracle explicitly separated from
   leave-one-repeat-out diagnostics. If alternatives rarely help, improve the
   action design on new development data before scaling the controller.
2. **Separate difficulty routing from reasoning-state value.** Add a
   question-only control and multiple prefixes/seeds per problem. Hold out
   whole questions; report within-problem action contrasts. This requires a
   new experimental protocol and new evaluation data.
3. **Test supervision efficiency.** Compare paired versus unpaired labels,
   relative versus absolute targets, and one/two/four repeats at matched
   label-acquisition budgets. Keep training tokens and CPU costs separate
   from deployment costs. The existing NoVerify/CountsOnly replays do not
   answer all of these questions.
4. **Add realistic resource variation.** Evaluate multiple remaining budgets
   and checkpoint locations, then genuinely sequential control. One-step
   intervention values assume the declared finalization policy; repeatedly
   applying them changes that continuation and needs new validation.
5. **Strengthen external evidence.** Add a faithful, budget-matched published
   controller/search baseline, another backbone, and MATH-500 with a fixed
   grader. Freeze method choices before a fresh confirmation set; quantify
   both uncertainty and actual latency overhead.

No extra paid run is authorized or started by this list. Its next selection
should follow the audited failure mode and a concrete compute estimate.

## Language for the manuscript

Use: "We investigate whether a small offline controller improves a frozen
solver's measured inference cost–accuracy frontier under this protocol."

Do not claim a universal first for counterfactual action supervision, a novel
cost–accuracy objective, universal superiority, formal calibration, or
guaranteed publication. A robust negative result can guide the next method,
but a polished plot alone does not supply the missing contribution.
