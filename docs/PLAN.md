# Initial development plan

Current progress: fixed-budget baseline code and offline harness tests are
present. Model/data loading, real inference and optional MATH grading still
need validation on the target runtime. Ownership below is still a suggestion.

## Suggested ownership — to be agreed within the team

| Member | Initial responsibility |
| --- | --- |
| Wenhe Ma | Model/data setup and real inference validation; later checkpoint persistence, four-action execution, and backend resource measurement |
| Panfeng Jiang | Baseline runner/configuration/logging; later paired rollout generation, value targets, controller training, and uncertainty calibration |
| Zhuowei Chen | Answer grading and summary validation; later confidence/metacognitive baselines, calibration/regret evaluation, and ablations |

See [the README division of work](../README.md#三人分工建议) for current file
ownership, first-stage deliverables, and shared interface conventions. Each
member implements, tests, runs experiments for, and documents their component.
Review interfaces and end-to-end integration together. These assignments are
suggested ownership, not commitments already agreed in the proposal.

## Milestone 1 — working experimental harness

- [ ] Agree on model, prompt, problem-level splits, sample IDs, and output schema.
- [ ] Define and record token, tool, latency, and controller costs.
- [ ] Run one real-model problem end to end, including answer finalization.
- [x] Implement fixed-budget baseline and correctness-checking code; test offline.
- [ ] Validate actual Qwen3 inference, dataset loading and MATH grading.
- [ ] Run a small three-budget development smoke test.
- [ ] Save per-problem outcomes and include failed/invalid answers.
- [ ] Reproduce the run from a clean environment.

## Milestone 2 — action-value learning

- [ ] Save exact prefixes and branch repeated STOP/CONTINUE rollouts.
- [ ] Implement confidence-based early stopping with validation-only tuning.
- [ ] Define cost-sensitive value labels and within-prefix comparisons.
- [ ] Train the lightweight controller using regression and ranking losses.
- [ ] Add uncertainty calibration and budget/state features.

## Milestone 3 — complete the proposal's method and comparisons

- [ ] Add meaningful, eligible Python/SymPy VERIFY checks.
- [ ] Add and document the alternative-strategy RESTART action.
- [ ] Generate repeated paired outcomes for all eligible actions.
- [ ] Implement the budget-matched metacognitive-control baseline.
- [ ] Document any simplifications instead of claiming exact reproduction.

## Milestone 4 — final evaluation

- [ ] Evaluate on held-out GSM8K and MATH-500 problems.
- [ ] Report accuracy–total-cost curves including controller overhead.
- [ ] Report action-value calibration and offline-oracle regret.
- [ ] Run verification, counterfactual-training, and budget-awareness ablations.
- [ ] Record uncertainty and failures and write the report jointly.

VERIFY and RESTART are planned scope, not optional omissions. A reduction
in scope must be agreed and reported. Checked items indicate code/offline
progress only, not completed research experiments.
