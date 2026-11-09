# Proposal alignment checklist

Source: the team's supplied COMSE6998-007 Fall 2026 proposal screenshot.
This table distinguishes code progress from real-model experimental validation.

| Proposal commitment | Scaffold location | Implementation status |
| --- | --- | --- |
| Freeze an open-weight reasoning LLM | voc_baseline/inference.py | Two real frozen Qwen3-0.6B development pilots complete |
| Save partial reasoning checkpoints | voc_baseline/runner.py, inference/ | Exact-token API exercised on real 256-token development checkpoints |
| Fork from identical prefixes | voc_controller/ | Real paired action rollouts saved; repeated 20-question development sample |
| STOP, CONTINUE, VERIFY, RESTART | inference/, controller/ | Four actions exercised in single-decision pilots; independent online evaluation pending |
| Python/SymPy verification with eligibility | voc_controller/state.py | Verify v2 arithmetic AST exercised on 5 eligible questions; no natural incorrect claims checked; broader symbolic checks pending |
| Repeated outcome-based rollouts | voc_controller/pipeline.py | 130 complete paired real rollouts in full-answer pilot |
| Cost-sensitive action-value targets | voc_controller/pipeline.py | Mean incremental-cost targets and standard errors implemented |
| Lightweight uncertainty-calibrated controller | voc_controller/model.py | CPU-fitted on 13 real training questions / 7 calibration questions; independent validation pending |
| Causal state features and remaining budget | voc_controller/state.py | Implemented; multi-budget training experiments pending |
| Value regression plus within-prefix ranking | voc_controller/model.py | Implemented and checked on synthetic data |
| Fixed-budget CoT baseline | voc_baseline/, configs/ | Code present; complete held-out matched comparison pending |
| Confidence-based early stopping | baselines/ | Not implemented |
| Budget-matched metacognitive control | baselines/ | Method choice pending |
| Held-out GSM8K and MATH-500 | evaluation/ | Not run |
| Accuracy versus total measured inference cost | voc_baseline/runner.py | Development token-proxy frontier and question-bootstrap intervals implemented; independent full-cost curves pending |
| Count token, tool, and controller costs | voc_baseline/runner.py | Raw token/tool/solver costs logged; offline CPU controller timing separate; deployment overhead not yet established |
| Action-value calibration | voc_controller/model.py | Empirical validation residual calibration and error diagnostics implemented |
| Regret versus offline rollout oracle | voc_controller/evaluate.py | Validation sampled one-step oracle diagnostics implemented |
| Verification ablation | evaluation/ | Not run |
| Counterfactual-training ablation | evaluation/ | Not run |
| Budget-awareness ablation | evaluation/ | Not run |
| Improvement after accounting for controller overhead | README.md | Research goal, not a result |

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
No independent learned-policy improvement, multi-step policy, formal calibration
guarantee, or complete proposal evaluation is claimed. The current evidence and
publication-oriented next steps are in [the research plan](TRADEOFF_RESEARCH_PLAN.md). See [current progress](PANFENG_PROGRESS.md) for
precise scope, commands, tests and outstanding experiments.
