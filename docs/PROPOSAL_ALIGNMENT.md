# Proposal alignment checklist

Source: the team's supplied COMSE6998-007 Fall 2026 proposal screenshot.
This table distinguishes code progress from real-model experimental validation.

| Proposal commitment | Scaffold location | Implementation status |
| --- | --- | --- |
| Freeze an open-weight reasoning LLM | voc_baseline/inference.py | Adapter code present; real-model run pending |
| Save partial reasoning checkpoints | voc_baseline/runner.py, inference/ | Baseline prefix IDs logged; checkpoint/action API pending |
| Fork from identical prefixes | rollouts/ | Not implemented |
| STOP, CONTINUE, VERIFY, RESTART | inference/, controller/ | Generation/finalization primitives present; four-action controller pending |
| Python/SymPy verification with eligibility | inference/ | Not implemented |
| Repeated outcome-based rollouts | rollouts/ | Not implemented |
| Cost-sensitive action-value targets | controller/, rollouts/ | Not implemented |
| Lightweight uncertainty-calibrated controller | controller/ | Not implemented |
| Causal state features and remaining budget | controller/ | Not implemented |
| Value regression plus within-prefix ranking | controller/ | Not implemented |
| Fixed-budget CoT baseline | voc_baseline/, configs/ | Code and offline checks present; real-model validation pending |
| Confidence-based early stopping | baselines/ | Not implemented |
| Budget-matched metacognitive control | baselines/ | Method choice pending |
| Held-out GSM8K and MATH-500 | evaluation/ | Not run |
| Accuracy versus total measured inference cost | voc_baseline/runner.py | Per-budget summaries implemented; research results pending |
| Count token, tool, and controller costs | voc_baseline/runner.py | Baseline token/time accounting present; tool/controller extensions pending |
| Action-value calibration | evaluation/ | Not implemented |
| Regret versus offline rollout oracle | evaluation/ | Not implemented |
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
