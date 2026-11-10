# Proposal alignment checklist

Source: the team's supplied COMSE6998-007 Fall 2026 proposal screenshot.
This table distinguishes code progress from real-model experimental validation.

| Proposal commitment | Scaffold location | Implementation status |
| --- | --- | --- |
| Freeze an open-weight reasoning LLM | voc_baseline/inference.py | Frozen Qwen3-0.6B pilots, prior30, primary50 and supplementary100 evaluations complete |
| Save partial reasoning checkpoints | voc_baseline/runner.py, inference/ | Exact-token API exercised on real 256-token development checkpoints |
| Fork from identical prefixes | voc_controller/ | Exact-prefix paired rollouts archived: 100 training/calibration and 150 held-out questions in the new study |
| STOP, CONTINUE, VERIFY, RESTART | inference/, controller/ | All four evaluated in the held-out single-decision paired table; primary frozen policies choose before generation; secondary sealed replay separately labeled |
| Python/SymPy verification with eligibility | voc_controller/state.py | Bounded rational AST; new study has23 training /39 test eligible states, only1 false test claim; no correction advantage established; symbolic checks pending |
| Repeated outcome-based rollouts | voc_controller/pipeline.py | New study1292 training rollouts at4 repeats and978 test rollouts at2; older studies preserved |
| Cost-sensitive action-value targets | voc_controller/pipeline.py | Mean incremental-cost targets and standard errors implemented |
| Lightweight uncertainty-calibrated controller | voc_controller/model.py | New gain/cost and confidence models fitted on70/30 questions; mainλ=.1 fails primary frontier improvement; empirical risk only |
| Causal state features and remaining budget | voc_controller/state.py | Implemented; multi-budget training experiments pending |
| Value regression plus within-prefix ranking | voc_controller/model.py | Legacy includes regression/ranking; GainCost uses paired difference ridge, without an explicit ranking loss; fits and saved choices reproduced |
| Fixed-budget CoT baseline | voc_baseline/, configs/ | Matched single-decision Continue rule tested; broader reasoning-budget grid pending |
| Confidence-based early stopping | voc_controller/gain_model.py, train_gain.py | Learned prefix-success predictor and frozen thresholds evaluated in both new cohorts with full overhead |
| Budget-matched metacognitive control | voc_controller/meta.py | Fully counted SelfAssess evaluated on150 questions, all control outputs valid; faithful tree-search reproduction pending |
| Held-out GSM8K and MATH-500 | voc_controller/compare.py | GSM8K studies complete. A matched 50-question MATH-500 evaluation covers two fixed budgets, confidence, SelfAssess and frozen VoC. [Results, costs and diagnostics](ZHUOWEI_MATH50_RESULTS.md). |
| Accuracy versus total measured inference cost | scripts/plot_comparison.py | Three cohorts have token/solo-latency frontiers, all-baseline matched-budget gaps and60/70/80% equal-quality costs |
| Count token, tool, and controller costs | voc_controller/compare.py | Input/output tokens, tool time, solver time and VM-measured controller overhead recorded; final dollar billing pending |
| Action-value calibration | voc_controller/model.py | Empirical calibration on GSM8K and MATH-500. The [50-question report](ZHUOWEI_MATH50_RESULTS.md) gives action-value RMSE, binned calibration gaps and empirical coverage for relative-action widths. |
| Regret versus offline rollout oracle | scripts/diagnose_saved_values.py | GSM8K and MATH-500 diagnostics report the optimistic same-repeat oracle and the signed leave-one-repeat-out gap. [MATH-500 diagnostics](../artifacts/zc-math50/value_diagnostics.json). |
| Verification ablation | scripts/gain_ablations.py | NoVerify label/head-removal variant trained and choices sealed before outcomes; secondary offline replay, no reliable utility advantage |
| Counterfactual-training ablation | scripts/zc_counterfactual_ablation.py | Matched-label retrospective GSM8K replay on 30 test questions complete. See [results](ZHUOWEI_COUNTERFACTUAL_ABLATION.md). |
| Budget-awareness ablation | Team budget study | Matched-data budget-aware and budget-blind models were frozen for the separate GSM8K study. [Team protocol and status](https://github.com/kerwinchen021/voc-llm-reasoning/blob/c1dac06c3028c161ce1765fc3aa8fd85bae426da/README.md#current-status). |
| Improvement after accounting for controller overhead | docs/TRADEOFF_TEST30_RESULTS.md | Not established; new prespecified primary point61%/1008.09tokens versus Continue66%/977.93; supplementary results do not replace it |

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
100-question/four-repeat training acquisition completed1292 paired rollouts
(70 fit /30 calibration), and all grades and CPU fits reproduce. The primary
50-question evaluation completed336 rollouts; a metadata-only timing rule
selected100 additional frozen-policy questions, which completed642 rollouts
under the same cumulative budget. After pushed choice seals, all outcomes were
audited; the main method did not improve the primary frontier. See the
[complete results](GAIN_STUDY_RESULTS.md).
The [methods manuscript draft](PAPER_DRAFT.md) states the one-decision scope,
prior-work distinctions and outstanding publication evidence. New plotting and
read-only audit tools cover matched-budget advantages, equal-quality costs,
saved decisions, pinned grading and noisy oracle diagnostics. These are
implemented and applied to the completed frozen study.

CountsOnly and NoVerify variants were fitted using only the same training and
calibration partitions. Primary and supplementary choices were sealed without
outcome files and pushed before unblinding. The NoVerify
variant is a secondary offline action/label-removal ablation, not evidence that
an actual GPU collection saved verification costs. It does not complete the
proposal's counterfactual-supervision or budget-awareness ablations. The
[reproduction guide](GAIN_STUDY_REPRODUCIBILITY.md) records these distinctions.


## 2026-11-09后续：共享头Crossfit开发阶段

已在不改变冻结LLM/动作/完整回答协议的条件下，补充100个训练题与1312条rollout，
用200题训练开发池完成嵌套CV及共享头六价格曲线。外层验证完整保留，
官方评分和CPU重算通过。预设λ=.1支出门槛未通过，没有使用最后50个独立测试题。
这补充了稳定选型与成本曲线的工程证据；不是新的独立性能结论。
价格无关经验惩罚不能称为正式Q区间；固定剩余token预算仍不能证明跨预算泛化。
MATH-500、更强/更多基座与正式反事实、预算感知消融仍待完成。
[完整后续结果](CROSSFIT_REFINEMENT_RESULTS.md)。
