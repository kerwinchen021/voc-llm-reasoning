# Proposal alignment checklist

Source: the team's supplied COMSE6998-007 Fall 2026 proposal screenshot.
This table distinguishes code progress from real-model experimental validation.

| Proposal commitment | Scaffold location | Implementation status |
| --- | --- | --- |
| Freeze an open-weight reasoning LLM | voc_baseline/inference.py | Adapter code present; real-model run pending |
| Save partial reasoning checkpoints | voc_baseline/runner.py, inference/ | Exact token checkpoint/action API implemented in voc_controller; real-model validation pending |
| Fork from identical prefixes | voc_controller/ | Implemented; fixture checks only |
| STOP, CONTINUE, VERIFY, RESTART | inference/, controller/ | Four actions implemented for one-decision terminal policy; real-model validation pending |
| Python/SymPy verification with eligibility | voc_controller/state.py | Bounded arithmetic AST checks only; broader SymPy verification pending |
| Repeated outcome-based rollouts | voc_controller/pipeline.py | Implemented; real-model sampling pending |
| Cost-sensitive action-value targets | voc_controller/pipeline.py | Mean incremental-cost targets and standard errors implemented |
| Lightweight uncertainty-calibrated controller | voc_controller/model.py | Linear ensemble with empirical residual calibration; real validation pending |
| Causal state features and remaining budget | voc_controller/state.py | Implemented; multi-budget training experiments pending |
| Value regression plus within-prefix ranking | voc_controller/model.py | Implemented and checked on synthetic data |
| Fixed-budget CoT baseline | voc_baseline/, configs/ | Code and offline checks present; real-model validation pending |
| Confidence-based early stopping | baselines/ | Not implemented |
| Budget-matched metacognitive control | baselines/ | Method choice pending |
| Held-out GSM8K and MATH-500 | evaluation/ | Not run |
| Accuracy versus total measured inference cost | voc_baseline/runner.py | Per-budget summaries implemented; research results pending |
| Count token, tool, and controller costs | voc_baseline/runner.py | Baseline token/time accounting present; tool/controller extensions pending |
| Action-value calibration | voc_controller/model.py | Empirical validation residual calibration and error diagnostics implemented |
| Regret versus offline rollout oracle | voc_controller/evaluate.py | Validation sampled one-step oracle diagnostics implemented |
| Verification ablation | evaluation/ | Not run |
| Counterfactual-training ablation | evaluation/ | Not run |
| Budget-awareness ablation | evaluation/ | Not run |
| Improvement after accounting for controller overhead | README.md | Research goal, not a result |

## Explicitly proposed engineering choices, not original commitments

The 20-problem development sample, 512/1024/2048 token budgets, 128-token
answer allowance, directory structure, and individual ownership assignments
are suggestions. Agree on them as a team before final experiments.

The proposal does not mandate s1 or a particular model checkpoint. The
example Qwen3-0.6B checkpoint is also an engineering suggestion.
The related-work references are not interchangeable with the baseline classes.

## Panfeng implementation update — 2026-11-08

The table above has been updated for this branch. The current branch
now implements exact-token checkpoints, paired rollouts, incremental Q labels,
a regression/ranking controller ensemble, empirical calibration, single-decision
online evaluation and validation-set sampled-oracle regret. VERIFY is limited
to bounded arithmetic equalities. Only fixture/synthetic validation has run;
no real-model result, multi-step policy, formal calibration guarantee, or complete
proposal evaluation is claimed. See [current progress](PANFENG_PROGRESS.md) for
precise scope, commands, tests and outstanding experiments.
