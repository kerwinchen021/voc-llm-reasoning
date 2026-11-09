# Proposal alignment checklist

Source: the team's supplied COMSE6998-007 Fall 2026 proposal screenshot.
This table distinguishes code progress from real-model experimental validation.

| Proposal commitment | Scaffold location | Implementation status |
| --- | --- | --- |
| Freeze an open-weight reasoning LLM | voc_baseline/inference.py | Frozen Qwen3-0.6B development pilots and 30-question held-out comparison complete |
| Save partial reasoning checkpoints | voc_baseline/runner.py, inference/ | Exact-token API exercised on real 256-token development checkpoints |
| Fork from identical prefixes | voc_controller/ | Real paired action rollouts saved; repeated 20-question development sample |
| STOP, CONTINUE, VERIFY, RESTART | inference/, controller/ | All four evaluated in the held-out single-decision paired table; primary frozen policies choose before generation; secondary sealed replay separately labeled |
| Python/SymPy verification with eligibility | voc_controller/state.py | Arithmetic AST on 5 training / 8 test eligible questions; all checked claims true, no correction benefit established; symbolic checks pending |
| Repeated outcome-based rollouts | voc_controller/pipeline.py | 260 complete training rollouts from 20 same prefixes; 196 held-out rollouts from 30 new questions |
| Cost-sensitive action-value targets | voc_controller/pipeline.py | Mean incremental-cost targets and standard errors implemented |
| Lightweight uncertainty-calibrated controller | voc_controller/model.py | Fitted on 13 / 7 questions with 2- versus 4-repeat labels; held-out comparison complete, no reliable frontier improvement |
| Causal state features and remaining budget | voc_controller/state.py | Implemented; multi-budget training experiments pending |
| Value regression plus within-prefix ranking | voc_controller/model.py | Implemented, fitted on real data, cloud/CPU fit and saved choices reproduced |
| Fixed-budget CoT baseline | voc_baseline/, configs/ | Matched single-decision Continue rule tested; broader reasoning-budget grid pending |
| Confidence-based early stopping | voc_controller/gain_model.py, train_gain.py | Implemented learned prefix-success predictor and calibration-selected thresholds; new independent evaluation pending |
| Budget-matched metacognitive control | voc_controller/meta.py | Fully counted single-call SelfAssess implemented; faithful metacognitive tree-search reproduction remains pending |
| Held-out GSM8K and MATH-500 | voc_controller/compare.py | 30 unseen GSM8K test questions complete; MATH-500 pending |
| Accuracy versus total measured inference cost | scripts/plot_comparison.py | Independent token/latency curves with shared prefix, paired intervals and same-budget fixed-mixture comparison complete |
| Count token, tool, and controller costs | voc_controller/compare.py | Input/output tokens, tool time, solver time and VM-measured controller overhead recorded; final dollar billing pending |
| Action-value calibration | voc_controller/model.py | Empirical calibration plus separately labeled held-out saved-value diagnostics; no coverage guarantee |
| Regret versus offline rollout oracle | scripts/diagnose_saved_values.py | Validation and test sampled one-step oracle diagnostics; optimistic oracle bias explicitly retained |
| Verification ablation | evaluation/ | Not run |
| Counterfactual-training ablation | evaluation/ | Not run |
| Budget-awareness ablation | evaluation/ | Not run |
| Improvement after accounting for controller overhead | docs/TRADEOFF_TEST30_RESULTS.md | Not established in the independent 30-question study; original and post-hoc scoring both reported |

## Explicitly proposed engineering choices, not original commitments

The development sample, budget grids, directory structure and suggested ownership
are engineering choices rather than proposal requirements. The initial 128-token
answer cap proved inadequate; the latest pilot uses a 4096-token cap and full answers.

The proposal does not mandate s1 or a particular model checkpoint. The
example Qwen3-0.6B checkpoint is also an engineering suggestion.
The related-work references are not interchangeable with the baseline classes.

## Panfeng implementation update — 2026-11-08

The table above has been updated for this branch. The current branch
now implements exact-token checkpoints, paired rollouts, incremental Q labels,
a regression/ranking controller ensemble, empirical calibration, single-decision
online evaluation and validation-set sampled-oracle regret. VERIFY is limited
to bounded arithmetic equalities. Two real 20-question development pilots and a local accuracy–cost sweep have run.
The held-out follow-up and same-prefix repeat-investment study are in
[the 30-question results report](TRADEOFF_TEST30_RESULTS.md). No independent
learned-policy improvement, multi-step policy, formal calibration
guarantee, or complete proposal evaluation is claimed. The current evidence and
publication-oriented next steps are in [the research plan](TRADEOFF_RESEARCH_PLAN.md). See [current progress](PANFENG_PROGRESS.md) for
precise scope, commands, tests and outstanding experiments.

## 2026-11-09 gain/cost study

The new [preregistered study](GAIN_STUDY_PROTOCOL.md) adds paired correctness-gain
and token-cost heads, fit-only text features and same-data Legacy controls. Its
100-question/four-repeat training acquisition completed 1292 paired rollouts
(70 fit / 30 calibration), and all grades and CPU fits reproduce. The primary
50-question evaluation completed 336 rollouts; a metadata-only timing rule
selected 100 additional frozen-policy questions under the same cumulative
budget. No outcome table or scores have been inspected; performance is pending.
The [methods manuscript draft](PAPER_DRAFT.md) states the one-decision scope,
prior-work distinctions and outstanding publication evidence. New plotting and
read-only audit tools cover matched-budget advantages, equal-quality costs,
saved decisions, pinned grading and noisy oracle diagnostics. These are
implementation progress, not new experimental results.

CountsOnly and NoVerify variants were fitted using only the same training and
calibration partitions. Primary choices are sealed without outcome files;
supplementary choices must be sealed and pushed before unblinding. The NoVerify
variant is a secondary offline action/label-removal ablation, not evidence that
an actual GPU collection saved verification costs. It does not complete the
proposal's counterfactual-supervision or budget-awareness ablations. The
[reproduction guide](GAIN_STUDY_REPRODUCIBILITY.md) records these distinctions.
