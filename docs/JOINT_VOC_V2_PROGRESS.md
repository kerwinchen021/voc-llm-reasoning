# 联合控制第二轮进展

2026-11-11，`panfeng-jiang`。本轮用户把累计上限提高到USD55，并明确允许今天按真实阶段超过5次提交。
上轮封账USD41.660253、旧GPU全部停止且上轮临时资源删除。本轮已申请单张新加坡L4；历史账与预留不会重置。

## 已完成

- 保存上轮64题诊断：20题Stop、16题128、28题512；相对Fixed512胜2题、负4题。
  穷举每批65536个组合证明原搜索已达到原预测目标最优，所以不把搜索升级虚构成性能进步。
- 保存资源/准确率预测诊断与跨策略1个prefix差异。诊断只用于新设计，不能把旧64题重新称为新独立集。
- 完成联合控制器原型：配对Fixed512参考价值头、因果算术检查特征、剩余action资源头，
  同时约束预测费用和时间并保护预测质量。基线回退仍计入已支付的特征和控制器开销。
- 七项新测试覆盖质量约束、风险惩罚、付费回退、资源向量化、结束/剩余额度和算术特征无gold输入。

第一阶段181项CPU测试通过；六动作完整阶段全套195项CPU测试通过。

这些是代码与训练设计进展，尚无新版真实GPU准确率或省费结果。
主约束是模型预测，不是实际GPU费用/延迟或总体准确率的绝对保证。

## 后续正在实现

登记新训练128题和隔离测试bank；缓存旧384题特征。完成分组交叉拟合、资源校准、
训练内选型、24配置评测、源码/决策封存和55美元累计云端保护，再申请GPU运行。
最终仍输出同准确率、同资源、联合约束三实验与全部有利/不利结果。

[详细设计与论文范围](JOINT_VOC_V2_PLAN.md) ·
[上轮完整独立结果](BATCH_VOC_INDEPENDENT_RESULTS.md) ·
[预算授权记录](../artifacts/joint-voc-20261111/AUTHORIZATION.json) ·
[诊断与穷举证据](../artifacts/joint-voc-20261111/PREVIOUS_VERSION_DIAGNOSIS.json)

## 六动作训练与运行管线阶段

- 已登记全新train128与隔离test128 bank；test64/96为嵌套子集，测试规模只由训练题计时决定。GSM8K官方train分割内问题隔离，不是官方test排行榜。
- 复用384题特征，重新核对1387个动作训练目标，加入此前未用于预算控制器的199题Restart、53题Verify标签；不支付旧特征forward。
- 完成六动作配对价值回归、两种核带宽、分组嵌套选型、非负剩余资源回归、动作误差与资源差值风险校准。新模型全部训练内选择。
- 规划器按预测成功率、输入/输出长度、调用次数和工具开销安全剪枝，再精确枚举批内组合；保留参考策略。预测最优不代表真实支配。
- 24配置评测额外加入固定Verify/Restart及三项消融，包含所有已发生特征、规划、落盘与推理时间。冻结核心的intervention-prefix列表会附加continuation；独立预执行prefix单独保存并核对，未修改历史核心。
- CPU合成集完整走通12候选、4外层嵌套分组、资源校准和序列化；旧训练输入上的规划约13–47毫秒。这些均不是新版性能结果。
- 新USD55运行保护承接USD41.660253历史账，另加USD0.25预留；SG L4保护价1.10/h下最多10小时，最坏规划USD52.910253，另外保留关机余量。旧USD45脚本保持历史规则。

GPU启动前将保存全部源码、银行、测试与预算；完成后再发布新模型、真实三实验、表格和图。仍没有新版GPU性能声明。

## 实际运行开始

2026-11-11约07:23UTC分配到asia-southeast1-c单张L4，23034MiB，驱动580.178.04。执行源码/资源封存提交`70fe454`已推送，原始两台机器仍TERMINATED。新保护账起点USD41.910253含额外USD0.25预留，provider最长10小时，guest更早截止；按1.10/h最坏USD52.910253。先6动作smoke，再采集/训练/训练题计时/冻结测试规模/新测试/归档/停止。此处不是新版结果，旧64题报告保留。

## 训练采集四分之一与复现检查

截至2026-11-11约08:38UTC，前32题完整采集结束，157/608批、1256/4864条动作结果，0错误。新增的独立GPU smoke审计复现全部48请求的精确引擎事件、输入/输出token、预算和种子：Continue29、Restart8、Stop8、实际Verify3。前30份历史dataset manifest共886个唯一题目ID与新train128/test128均无交集；此检查补充原登记的题目文本排除规则。全套197项CPU测试通过，包含检查点差异与胜负记录保留测试。

[新版方法文档](JOINT_VOC_V2_METHODS.md)已写明Fixed512参考三目标价值头、剩余批资源头、质量/费用/时间约束、付费回退、嵌套选择和三实验定义。历史论文草稿保留原结果，并明确其方法部分属于旧版本。新审计会保留跨策略在线检查点的不一致，不通过重试或删题改善结果。当前仍无新版独立准确率/资源优势结论。
# 11 November,11:50UTC: authentication interruption

Code phases`9c2e670` and`0277080` are pushed on`panfeng-jiang`. All214 local tests
pass; training-only diagnostics and the separate CPU-validated LoRA prototype
are documented in[the development report](JOINT_VOC_TRAINING_DIAGNOSTICS.md).
No additional GPU or LoRA language-model training was started.

Google Cloud CLI now requires reauthentication. Last successful observation:
4,608/4,864 training action results,576/608 batches,zero errors at11:50:12UTC.
The current remote state is unverified. Browser recovery was unavailable because
the tool reported a locked Mac and disabled local browser access. The user has
been asked to renew the original CLI account login; no alternate credentials or
security bypass were attempted.

The existing detached worker retries observation without replaying the job.
Previously verified guest/provider protection remains scheduled for17:17/17:27UTC,
with a registered worst-case cumulative planning totalUSD52.910253 belowUSD55.
This is not a new observation of stopped hardware or a final invoice. Results
remain on the persistent disk. Recovery must reconcile the original job and
close its allocation ledger before any new allocation or archival restart.
Independent test outcomes have not been opened, and no new performance result
is claimed. The next step is immutable training/model preservation, then the
causal-choice Git seal, complete audit and all three experiment exports.

## 11 November,13:49UTC: recovered original job and saved training/model stage

Renewed CLI login restored access to the same original L4. The two historical
VMs were confirmed TERMINATED; no new allocation was created. Conservative
cumulative planning wasUSD48.909614 at that observation, not a final invoice.
The original provider36000-second bound andUSD55 cumulative ceiling were checked.

Training completed608 batches/4,864 action results without errors. The512-question
fit selected semantic_math with ridge alpha100; the model froze at12:05:27UTC.
Training-side timing alone locked128 independent questions. The128×24 test started
at12:18UTC and was still running at recovery, with no outcomes opened locally.

The immutable training/model/freeze/hardware/study-plan files were downloaded,
audited and imported separately. All4,864 original-gold labels, exact token and
intervention ledgers reproduce. Local CPU re-fitting reproduces every numeric
value/resource parameter within1.78e-14. The first64-question development subset
also reproduces all seven file hashes from the completed128 collection. The
small training-only archive transfer occurred during independent evaluation;
no test batch is removed or rerun because of it.

The full128-question nested training diagnostic is a negative result: all16
validation blocks fall back to Fixed512, with identical76.9531% MC accuracy and
zero token savings. Physical deployment overhead still requires independent
measurement. The current frozen primary and all24 test configurations remain
unchanged; these findings do not replace the upcoming test results.

## Prospective representation-learning extension, before opening v2 outcomes

The optional[LoRA confirmation protocol](LORA_VOC_CONFIRMATION_PROTOCOL.md) is
implemented and registered while the frozen v2 test continues. It uses a separate
question-held-out bank and12 same-question controls/settings, including the exact
v2 primary and an accuracy-only LoRA control. No additional GPU was started.

All222 local tests pass. A separate CPU integration test exercises all56 adapter
sites in a tiny random Qwen architecture, verifies unchanged frozen weights and
independently reads actual safetensors bytes with NumPy; no pretrained weights
or cloud GPU are used. This is implementation evidence, not trained-model quality.

The new launcher requires the original successful archive and closed provider
timestamps, carries every earlier charge plus new reserves, and restarts only
the same temporary L4 with independent provider/guest limits. It refuses an
insufficient residual allowance underUSD55. Source/model/choices stay sealed
before new outcomes, and the old controller receives its original frozen FP16
features rather than the new learned features.

The analysis/plot/table infrastructure now accepts both registered suites while
retaining the v2 primary,8-vs16 family comparison and6-vs18 objective comparison.
The new suite uses4-vs8 and3-vs9 respectively. All estimands, common-block bootstrap
rules, infeasible draws, dense LP contours and descriptive-only fits remain the
same. Distinct question cohorts are not pooled into a common accuracy frontier.

## Completed128-question v2 results and trained LoRA preservation

The v2 study completed128×24 requests without runtime errors. Causal seal
`7a53f00` was pushed before opening batches. Full grading/token/request/resource
audits passed, followed by10,000 common-block draws, CSV/Markdown tables and six
PNG/PDF/SVG figure sets. All six PNGs were visually inspected; dense contour
lines remain while fewer labels prevent text overlap. All161 imported raw files
retain their exact hashes.

The predeclared primary matched99/128 accuracy but cost1.32% more and took1.67%
longer; all16 batches fell back to512. Utility reached103/128, saving37.45% GPU
dollars and29.28% time against Fixed1536 at104/128. Fixed Verify also reached
103/128 for less money. This best-observed selection is exploratory. The three
matched-resource comparisons do not establish a general frontier improvement.
See[the complete result report](JOINT_VOC_V2_RESULTS.md), which preserves
infeasible draws, negative results and the identical-grade interval limitation.

The original GPU was stopped and its complete archive verified. Closed cumulative
planningUSD51.077836 carries into the same temporary L4's separately guarded
restart; the new worst-case total isUSD54.477836. A local interpreter launch error
occurred before any provider request and added no GPU allocation; the validated
virtual environment then launched the registered source successfully.

LoRA source90f7a09 trained1,216,850 adapter/head parameters while keeping the
answering LLM frozen. The four outer splits, final model, actual safetensors,
OOF features/values and resource calibration are preserved and pass independent
training audit: maximum OOF numeric difference0.0002104 and resource difference
2.49e-14. A new128×12 confirmation is running with its outcomes still opaque.
The LoRA training archive was saved during testing; no batch is dropped or rerun
because of that transfer. No held-out LoRA quality advantage is claimed yet.

## Final LoRA confirmation, analysis and publication

The prospective follow-up finished all128×12 requests/192 batches with zero
runtime errors. The complete37MB archive was copied locally, hash verified and
the L4 stopped. All three project VMs were confirmedTERMINATED. The new session
used7288 rounded allocated seconds; carrying the priorUSD51.077836, another.10
reserve andUSD2.226889 guard charge gives cumulative **USD53.404725<55**.
This is conservative planning, not an invoice or verified credit balance.

Commit`6e7f720` preserved every model/decision/feature before outcomes were opened.
Full LoRA audit passed:1536 official grades reproduced, decisions reproduced to
9.09e-13, all model/OOF/calibration artifacts verified, and no changed raw files.
The primary's four checkpoint mismatches and every outcome remain. The10,000
common-block bootstrap analysis, three-experiment CSV/Markdown tables, secondary
old-controller comparison and strict3-vs9 controls are complete. Six PNG/PDF/SVG
figure sets were produced, with all six PNGs visually inspected.

The registered primary scores95/128 (74.22%), versus Fixed512's92/128 (71.88%):
+2.34pp accuracy,2.75% GPU-dollar saving and14.23% mean-time saving. Accuracy and
cost intervals include zero. Against old v2 on the same new questions it answers
two fewer correctly while saving4.06% cost and15.73% time. The primary's19.06s
time cap, alone or jointly with its dollar cap, gives a+1.17pp frontier point
estimate, with intervals including zero. Dollar-only comparisons favor the full
baseline frontier; Fixed512's joint caps favor baseline by1.15pp. No universal
dominance or faithful prior-paper win is claimed.

README now presents the new cohort's three experiments, all baseline controls and
actual empirical contours. The earlier v2/64-question results remain separate.
The full report is[LORA_VOC_CONFIRMATION_RESULTS.md](LORA_VOC_CONFIRMATION_RESULTS.md).
Batch diagnostics retain the0.75 setting's nonmonotonic physical cost, motivating
better batch-cost calibration and scheduling before another fresh evaluation.
The final preservation is followed by cleanup of only this round's temporary
VM/boot disk/image; the two original stopped VMs/disks are retained.

Full results were pushed in`f8751de` before cleanup. Provider verification then
confirmed deletion of the temporary Singapore VM, its100GB boot disk and the
copied environment image. The original twoVMs remainTERMINATED and both original
100GB disks remain. No routers, reserved addresses or pending operations remain.
The preserved disks can continue storage charges. The filtered provider record
and private-state hashes are in`artifacts/lora-voc-20261111/CLEANUP_VERIFIED.json`.
No new paid experiment is running or scheduled.

## Batch8 CPU optimization and external-baseline audit

The next request targets equal-accuracy dollar/time savings and both matched-cost
and jointly constrained accuracy improvements. Added an independent19-feature
paired physical-cost model, grouped calibration diagnostics and a bounded
quality-floor allocator. The existing immediate per-request completion backend
was already active; no duplicate barrier-removal gain is claimed. Causal tail,
stage proxies and action interactions replace the insufficient seven-feature
description. Old componentwise token pruning is not used because dispersion
features invalidate its dominance assumption.

On128 training questions/608 resource contexts, four grouped resource folds
reduce batch-wall difference RMSE11.7454→10.0855s and mean-latency difference
RMSE2.5364→2.2877s. Upstream LoRA OOF predictions remain fixed, so these are not
nested whole-pipeline or independent confirmation results. Three inner resource
folds fit the error buffers without outer held contexts. A risk-adjusted quality
floor still falls back on all16 blocks; no new actual GPU savings are claimed.
The point-floor ablation also fails to maintain training MC accuracy. This
identifies action-gain reliability as the next training bottleneck.

Official regional SKUs were refreshed read-only. Singapore L4/g2-standard-4
remainsUSD0.872018928/hour for GPU+CPU+RAM, with aUSD1.10/hour conservative guard.
The proposed stages are newUSD5 for at most4 GPU hours of training/calibration,
then a conditional, separately authorized newUSD15 for at most12 GPU hours of
confirmation. Neither budget increase is authorized; no launch guard was changed
and no new GPU requested. Prior planningUSD53.404725 carries forward.

Read the two proposal papers and the available Knowing When to Quit author code.
Both papers already account for computation. Current Fixed512/old-VoC/objective
ablations are not faithful prior-paper replications. Dynamic abstention differs
from finalizing an answer, so coverage/selective accuracy and fallback costs need
explicit treatment. The[baseline status](BASELINE_COMPARISON_STATUS.md) and
[next compute plan](BATCH_TAIL_OPTIMIZATION_PLAN.md) document these requirements.
