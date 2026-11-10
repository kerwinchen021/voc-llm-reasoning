# Proposal alignment checklist

Source: the team's supplied COMSE6998-007 Fall 2026 proposal screenshot.
This table distinguishes code progress from real-model experimental validation.

| Proposal commitment | Scaffold location | Implementation status |
| --- | --- | --- |
| Freeze an open-weight reasoning LLM | voc_baseline/inference.py | Frozen Qwen3-0.6B: prior studies and new B150/C50 budget evaluations complete; separate0.6B/1.7B/4B resource development grid complete on24 shared questions |
| Save partial reasoning checkpoints | voc_baseline/runner.py, inference/ | Exact-token API exercised on real 256-token development checkpoints |
| Fork from identical prefixes | voc_controller/ | Exact-prefix paired rollouts archived: 100 training/calibration and 150 held-out questions in the new study |
| STOP, CONTINUE, VERIFY, RESTART | inference/, controller/ | All four evaluated in the held-out single-decision paired table; primary frozen policies choose before generation; secondary sealed replay separately labeled |
| Python/SymPy verification with eligibility | voc_controller/state.py | Bounded rational AST; new study has23 training /39 test eligible states, only1 false test claim; no correction advantage established; symbolic checks pending |
| Repeated outcome-based rollouts | voc_controller/pipeline.py | New study1292 training rollouts at4 repeats and978 test rollouts at2; older studies preserved |
| Cost-sensitive action-value targets | voc_controller/pipeline.py | Mean incremental-cost targets and standard errors implemented |
| Lightweight uncertainty-calibrated controller | voc_controller/model.py | New gain/cost and confidence models fitted on70/30 questions; mainλ=.1 fails primary frontier improvement; empirical risk only |
| Causal state features and remaining budget | voc_controller/state.py, scripts/budget_gain.py | Causal features implemented; latest320-question training mixes measured0/128/512/1536 action allowances. Remaining5632 is still fixed, so unseen remaining-budget generalization is untested |
| Value regression plus within-prefix ranking | voc_controller/model.py | Legacy includes regression/ranking; GainCost uses paired difference ridge, without an explicit ranking loss; fits and saved choices reproduced |
| Fixed-budget CoT baseline | voc_baseline/, scripts/budget_trial.py | Four actual allowances0/128/512/1536 complete on B150 primary plus C50 supplementary; 1600 paired outcomes audited, full answers retain4096 allowance |
| Confidence-based early stopping | voc_controller/gain_model.py, train_gain.py | Learned prefix-success predictor and frozen thresholds evaluated in both new cohorts with full overhead |
| Budget-matched metacognitive control | voc_controller/meta.py | Fully counted SelfAssess evaluated on150 questions, all control outputs valid; faithful tree-search reproduction pending |
| Held-out GSM8K and MATH-500 | voc_controller/compare.py | Prior30/50/100 and separate B150/C50 complete; MATH-500 pending |
| Accuracy versus total measured inference cost | scripts/plot_comparison.py | Three cohorts have token/solo-latency frontiers, all-baseline matched-budget gaps and60/70/80% equal-quality costs |
| Count token, tool, and controller costs | voc_controller/compare.py | Input/output tokens, tools, full solver/controller costs recorded; official regional Spot rates verified, separate42-configuration physical dollar/latency grid audited; invoice/credit balance unknown |
| Action-value calibration | voc_controller/model.py | Empirical calibration plus separately labeled held-out saved-value diagnostics; no coverage guarantee |
| Regret versus offline rollout oracle | scripts/diagnose_saved_values.py | New saved-value diagnostics separate optimistic same-repeat and leave-one-repeat-out scores; neither treated as deployable oracle |
| Verification ablation | scripts/gain_ablations.py | NoVerify label/head-removal variant trained and choices sealed before outcomes; secondary offline replay, no reliable utility advantage |
| Counterfactual-training ablation | evaluation/ | Not run |
| Budget-awareness ablation | scripts/budget_gain.py | Matched-data320-question ablation independently evaluated: B150 aware71.33%/1155.07tokens, blind72%/1304.99; fixed remaining5632 still does not test unseen remaining-budget generalization |
| Improvement after accounting for controller overhead | docs/TRADEOFF_TEST30_RESULTS.md | Not established: old50 primary61%/1008.09 vs Continue66%/977.93; new B150 primary71.33%/1155.07 vs Fixed51271%/918.48; supplementary results do not replace either primary |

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

## 2026-11-09后续：真实多预算取舍与条件独立扩展

新A先导的20题/160实际预算分支及32策略已全部审计，四个固定推理档位真实执行；
低成本模式省65.5%tokens、准确率77.5%→70%，但主VoC全部选最长档位，尚无自适应优势。
密集等损失线以真实均值作点、明确公式作背景，固定主权重.1，并保存配对不确定性。
新B模型使用320训练题，含100题/800新全预算分支；其150题独立主评测及50题条件补充已全部审计，主结果未证明相对固定512的效率优势。
若时间与累计30美元守护允许，原冻结bank末50题只复用相同模型做补充，不替换主结果。
A启发的完整预算选型已另行登记/冻结，作为解封前CPU二级回放，不能冒充新的在线主实验。
这些预算档位仍是单次STOP/CONTINUE干预，不等同于多步控制，也不补齐SymPy、MATH-500
或正式反事实监督消融。详见[先导结果](BUDGET_PILOT_RESULTS.md)、
[扩展协议](BUDGET_LARGE_PROTOCOL.md)及[二级协议](FULL_BUDGET_SELECTION_PROTOCOL.md)。


## 2026-11-10：B/C解封、原终点保留与新增受控比较

完整选择在c723f53先推送，再解封B150/C50。原56策略和D52次级选择共21600个决策、
1600条预算rollout、全部官方gold、CPU重拟合和原始恢复字节均通过审计。
B150原VoC λ=.1得到71.33%/1155.07tokens，相对固定512的+.33点区间跨0，
却多25.76%tokens；D完整预算选型69%/1048.18也未改善前沿。
原150主终点、尾50和合并200补充分别保留。

新增同准确率资源节省、同资源准确率差距和联合美元/时间曲面，是对已冻结结果的描述性分析；
全部价格/硬预算及强baseline不删减，模型混合参考不冒充新实测控制器。
两种B/C启发的固定512默认CPU改进在原320题上做嵌套CV，均未通过开发支出门槛，
没有为它们启动新GPU测试。它们不是counterfactual-supervision ablation或新的独立确认。

最新累计预算45美元；0.6B/1.7B/条件4B的资源开发测量独立运行中。
本阶段不补齐MATH-500、多步控制、正式校准或两篇proposal论文的公平复现。
见[完整结果](BUDGET_LARGE_RESULTS.md)、[训练内改进](ANCHOR_REFINEMENT_RESULTS.md)及
[三组比较](INFERENCE_EFFICIENCY_EXPERIMENTS.md)。


## 2026-11-10：物理美元/等待时间测量完成

E完整选择先推送f7bc358，再解封六run。24个新开发题、三个基座、42配置、1008请求、462批次，
全部官方评分、冻结决策、token/call和计时通过；跨配置prefix差异完整报告，没有删题。
三组受控图与蓝色预算包络/红色样本混合最优参考均由真实配置计算，导出PNG/PDF/SVG和全部数值。

完整预算0.6B VoC对长推理在batch1同为19/24、GPU费用/时间省16.04%；在batch8却多25.48%费用、
准确率低4.17点。对强跨基座基线仍无整体优势，不能替代B150主结果或宣称优于proposal论文。
当前物理VoC测量只含λ=.1；其余价格物理测量、1.7B/4B控制器训练及尚缺proposal项继续明确保留。
七session保守规划USD31.55333低于45，GPU均停机、临时router/address为0；不是账单或余额。

[资源完整结果](MEASURED_COST_LATENCY_RESULTS.md) · [复现](MEASURED_COST_LATENCY_REPRODUCIBILITY.md)。
