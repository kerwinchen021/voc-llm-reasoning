# 30 题独立比较与训练投入对照

2026-11-09。分支：`panfeng-jiang`。本阶段完成了真实采样、训练投入对照、封存、独立测试分析、评分复核、图表、CPU 复现与云端收尾。

**结论：目前没有可靠证据证明 VoC 改善了准确率—成本前沿。** 原评分下，增加训练重复后的 λ=0.1 控制器比 Continue 少用 29.3% 生成 tokens，但准确率低 8.33 个百分点。发现并统一复核格式误判后，它在同预算固定策略随机混合之上的样本差为 +1.60 个百分点，探索性 95% 区间为 −2.95 至 +4.48，仍包含零。不能只凭省 tokens 或某个均值点宣称优胜。

## 固定设置与测试隔离

- 冻结 Qwen3-0.6B，revision `c1899de289a04d12100db370d81485cdf75e47ca`，FP16，torch 2.9.1+cu129 / transformers 4.57.6。
- GSM8K test revision `740312add88f781978c0658806c59bc2815b9866`，30 个新问题，selection seed=20261108；与 13 训练 / 7 校准问题逐题核验无重叠。
- prefix seed=42；checkpoint=256；Continue/Verify/Restart 推理步长上限 512；完整答案上限 4096；remaining budget=4608。temperature=.6、top_p=.95、top_k=20；Verify protocol v2。
- 每个合法动作两个配对重复，30 states / 196 rollouts。运行错误为 0；186 条原评分可解析、10 条 invalid_answer。194 条答案 EOS，2 条达到 4096 上限；没有删除失败或触顶样本。
- 旧 λ=0、0.1、0.8 模型在每题物理生成动作结果前保存选择；全部点均报告，没有看分数再选择 λ。
- 同前缀训练投入补充在未查看任何测试成绩时登记，保持同样 20 个训练/校准问题与原始 token 前缀，仅从每动作 2 次扩为 4 次，增加 130 条训练 rollout。新模型只用固定 λ=0.1、原拟合参数。
- 新模型是**封存后对完整动作表的离线重放**，没有冒充原始三模型的在线选择。它只读取测试 manifest 和 states 进行选择，不读取测试结果；模型与全部动作 SHA-256 在解封前以 commit `fc4d026` push。补充协议见 [REPEAT_INVESTMENT_PROTOCOL.md](REPEAT_INVESTMENT_PROTOCOL.md)。

## 全部策略的结果

主曲线使用开跑时的严格 numeric 评分。最后一列是解封后发现格式问题才增加的统一敏感性复核，不能追溯写成预先固定的主终点。所有 token 与延迟列相同，不涉及重新生成或重新选动作。

| 策略 | 原评分准确率 | 全生成 tokens/题 | 含控制器 solver 秒/题 | 格式复核准确率 |
| --- | ---: | ---: | ---: | ---: |
| Stop | 61.67% | 593.02 | 26.06 | 65.00% |
| Continue | 71.67% | 939.55 | 41.26 | 73.33% |
| Verify eligible，否则 Stop | 65.00% | 716.77 | 31.45 | 66.67% |
| Restart | 75.00% | 1072.53 | 46.76 | 76.67% |
| VoC λ=0，训练重复 2 次 | 63.33% | 677.18 | 29.90 | 68.33% |
| VoC λ=0.1，训练重复 2 次 | 61.67% | 661.17 | 29.20 | 66.67% |
| VoC λ=0.8，训练重复 2 次 | 61.67% | 593.02 | 26.06 | 65.00% |
| VoC λ=0.1，训练重复 4 次 | 63.33% | 664.10 | 29.33 | 68.33% |

全生成 tokens 包含共享 checkpoint；延迟包含 checkpoint、合法性判断、所选动作、工具和控制器。输入 tokens、工具调用和开销另外保存在 policy summary。一次真实实验生成所有 fork 的成本，不能当作单个部署策略的成本。重复先按题平均，bootstrap 单位为 30 道问题，**不是 60 个独立问题**；20,000 次共同题目重采样、seed=42。区间是点位探索性区间，不是同时置信带，也没有证明总体非劣性。

![原评分下的独立测试成本曲线](../artifacts/compare30-20261109/analysis/tradeoff.png)

可编辑/出版导出：[PDF](../artifacts/compare30-20261109/analysis/tradeoff.pdf)、[SVG](../artifacts/compare30-20261109/analysis/tradeoff.svg)、[CSV](../artifacts/compare30-20261109/analysis/policy_comparison.csv)。连线表示相应固定策略集合的输入无关随机混合可达位置，不表示未测过的 λ 必然落在线上。

### 应如何判断 trade-off

原评分下，旧 λ=0.1 相对 Continue 的准确率差为 −10.00 个百分点，95% 配对区间为 −16.67 至 −3.33；新模型为 −8.33，区间 −15.00 至 −1.67。新模型平均少用 29.32% tokens，区间 9.20%–45.60%；平均延迟少 28.92%。这些是有质量代价的节省。

必须进一步比较相同预算下的固定规则混合。原评分下：

| VoC 点 | 相同 token 预算下，超出固定混合前沿的准确率差 | 探索性 95% 区间 |
| --- | ---: | ---: |
| λ=0，2 次 | −0.76 个百分点 | −6.74 至 +2.04 |
| λ=0.1，2 次 | −1.97 个百分点 | −7.25 至 −0.41 |
| λ=0.8，2 次 | 0.00 | 同 Stop，退化区间 |
| λ=0.1，4 次 | −0.38 个百分点 | −5.66 至 +2.07 |

格式复核后，四次重复模型的同预算差变为 **+1.60 个百分点，区间 −2.95 至 +4.48**；旧 λ=0、0.1 分别为 +1.29、+0.01。评分格式会影响小样本前沿的方向，必须在下次采样前固定评分协议。现阶段既不应隐去原负结果，也不应把后验复核中的正均值当作证明。

Restart 在新样本均值上准确率最高；与 Continue 的差仅 +3.33 个百分点，原评分配对区间 −6.67 至 +13.33。它在此前 20 题上更差，因此不能根据一次小样本删除动作或宣称它稳定最佳。

## 训练投入是否值得

| 标签采集 | 不同问题数 | 训练 / 校准 | 配对 rollout | 含前缀生成 tokens |
| --- | ---: | ---: | ---: | ---: |
| 每动作 2 次 | 20 | 13 / 7 | 130 | 74,578 |
| 每动作 4 次 | 20 | 13 / 7 | 260 | 144,342 |

额外 69,764 tokens、50.31 分钟 T4 采样，标签生成量增加约 93.5%；云端 CPU 拟合仅 0.572 秒。原始 states 文件逐字节不变，旧 130 条结果完整保留，未增加不同问题数量。

两模型仅在 `gsm8k:test:948` 改变选择：旧模型 Verify，新模型 Continue。该题两次结果中 Verify 正确一次，Continue 正确两次，因此全体平均提高 **1.67 个百分点**，配对区间 **0 至 +5.00**；这是同一个问题贡献的变化，不能解释成稳定的小幅收益。每题 tokens 增加 2.93，延迟增加约 .123 秒。该变化在格式复核后也保持 +1.67 个百分点。

![同一批训练题的标签投入对照](../artifacts/compare30-20261109/analysis/training_investment.png)

固定 λ=.1 时，`ΔU=Δaccuracy−.1×Δtokens/1024` 的均值是 .01638，区间 0 至 .04914。仅按新增标签的 token 效用代价计算，点估计摊销情景为 416 次部署；区间下界没有正收益，所以**没有得到有保障的回本量**。这不是美元 ROI、同正确率节省或与 Continue 的回本证明，也未把历史试跑和全部研究成本假装为零。

## 发现的评分问题与保留原则

从相同固定版本的 [官方 GSM8K 数据](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866/main) 下载 test parquet，逐题对齐问题，并成功复现所有原始评分。新增独立 audit 只接受显式最终答案的前导货币符号，以及左右数值完全一致的有界算术等式；不从正文找幸运数字，不删除单位，不把 days 自动当成 hours。

五条输出的解析状态改变，其中四条由错误变为正确：Stop 的 $70 与 350、Restart 的 $70、Continue 的 $14,400。另一个 Continue 的 $3 被解析出来，但标准答案是 12，仍计错。`2 days` 对“多少 hours”的题不转换为正确；两个 4096-token 未完成答案仍计错。

`voc_baseline/grading.py` 的原严格语义、所有原始标签、模型和选择均未改。审计规则、所有改变条目、数据文件 SHA-256 与全体策略的敏感性统计保存在 [numeric_format_sensitivity.json](../artifacts/compare30-20261109/analysis/numeric_format_sensitivity.json)。这属于**解封后评分敏感性分析**；下轮应先验证并版本化正式评分器，再重新采集标签，不能将此轮测试后的改动再当作盲测。

## 控制器和 Verify 的诊断

| 策略 | Stop | Continue | Verify | Restart |
| --- | ---: | ---: | ---: | ---: |
| λ=0，2 次 | 25 | 4 | 1 | 0 |
| λ=0.1，2 次 | 26 | 3 | 1 | 0 |
| λ=0.8，2 次 | 30 | 0 | 0 | 0 |
| λ=0.1，4 次 | 26 | 4 | 0 | 0 |

新旧 λ=.1 的原评分动作价值 RMSE 对两次 rollout 均值分别为 .639/.611；经验预测区间覆盖约 89.8%/86.7%，同前缀非平局动作对排序正确率均约 62.3%。sampled-oracle utility regret 为 .199/.183。后者用同一小批结果选最优再评价，存在乐观偏差；这些后验诊断不能作为真实期望 regret 或校准覆盖保证。

可见的限制与待检验原因：

1. 只有 13 道拟合题和 7 道校准题；重复采样没有扩大问题覆盖。新模型的 Continue 优势校准宽度仍约 .741，保守规则大量回退 Stop。不能仅因区间宽就看测试分数降低阈值。
2. 当前特征主要是计数，没有充分表示题意与推理是否有用。所有实验只有同一个 checkpoint/remaining budget，不能证明有意义的预算感知。
3. 8/30 测试状态可 Verify，16 次检查的中间算式均成立；同一 8 题上 Verify 为 15/16，Continue 为 16/16，不能宣称 Verify 纠错有效。工具只检验算术等式，不证明建模、单位或题意正确。
4. `test:186` 的两条长答案达到 4096，主要在错误理解条件后反复推导。继续机械增大 token 上限未必解决问题，需要更好的状态判断和检查对象。
5. 控制器开销约 .3 毫秒/题，相对几十秒 solver 很小；目前主要瓶颈更像监督、泛化和决策质量，因果原因仍需消融检验。

## 运行、成本与可复现性

单张 Tesla T4 Spot / n1-standard-4，私有 IP、IAP、复用缓存。基础模型从未微调。

| 运行 | GPU 活跃时间（UTC） | 活跃时长 | 真实新增生成 tokens |
| --- | --- | ---: | ---: |
| 独立 30 题 | 02:47:42–04:23:43 | 96.01 分钟 | 127,692 |
| 新增训练重复 | 05:01:25–05:54:32 | 53.11 分钟 | 69,764 |
| 本轮合计 | 2026-11-09 | **149.12 分钟** | **197,456** |

两轮合计 8,947.474 秒，低于预设 10,800 秒累计保护；第二轮实际使用的最大时长设置为 4,919 秒。两次退出码均 0，均正常完成。最终两个实例都是 TERMINATED，Cloud Router 列表为空，临时 HTTP 8080 端口无监听，临时导出页已关闭。两个 100GB pd-standard 启动盘保留以恢复数据，仍有存储费。

新增授权仍为本轮 5 美元。1 美元/小时与 2 美元其他费用预留是保守规划，不是实时账单硬上限；最终账单仍滞后，没有把教育抵扣或未出账解释为免费。Google 说明 GPU 与 VM/磁盘/网络分开计费，Spot 价格可按日变化；停止 VM 后持久盘仍收费。[GPU 定价](https://cloud.google.com/products/compute/gpus-pricing)、[Spot 文档](https://docs.cloud.google.com/compute/docs/instances/spot)。

来源与复现核验：

- 主生成版本 `56b307b`。排除 Mac AppleDouble 元数据后的实际 Python 指纹 `82001cd512e561e3ca2f076bc2c8fa4391b6aa4248846e733fafc6ca9b45a208` 与 Git 相符；原 manifest 的含元数据指纹保留并解释。
- 补充生成 Python 指纹 `4dd34a77a5f7b4c014e0313e0b32d154341ffa23d16af66ac7aea1d62ba504af` 校验通过。六个干预/训练核心文件与原训练版本相同。
- 新模型 SHA 与解封前 registry 相同，本地 CPU 重新拟合的整个 artifact 数值最大差 `6.66e-16`；全部 120 个保存的控制器选择可复现。
- 原云端 summary 保存在 raw；修正共同开销统计顺序后的 summary 在 analysis，记录后处理源文件指纹。未修改采样结果或动作。
- 42 项本地测试通过；VM 运行前 40 项通过（缺绘图依赖的一项跳过）。两张真实图完成视觉检查。
- 审计核对完整动作/重复、派生种子、数据不重叠、模型/选择指纹、前缀原样保留和 token 台账。金融账户记录及完整实例私有元数据未放入结果归档。

原数据：[test raw](../artifacts/compare30-20261109/raw/)、[新增训练/模型](../artifacts/repeat4-investment-20261109/)。[完整统计](../artifacts/compare30-20261109/analysis/statistical_summary.json)、[完整性审计](../artifacts/compare30-20261109/analysis/integrity_audit.json)、[运行时长和来源](../artifacts/compare30-20261109/cloud/runtime_provenance.json)。

## 下一阶段按什么顺序做

1. **先固定测量方法**：把货币/等式边界案例纳入正式评分器新版本；保留单位错误、歧义和未完成答案。用独立样例验证后冻结，不凭这 30 题选择规则。完善同工具权限的 confidence early-stop 与 budget-matched metacognitive baseline。
2. **优先增加不同训练题**：先做 50 道新的训练/校准题，每动作 4 次；比较现有计数特征与能表示推理内容的冻结特征、分开拟合正确率与成本的设计。用训练/校准决定模型和阈值，保持所有特征在决策时可见。先提升标签/动作质量，再决定是否扩大模型。
3. **验证 Verify 是否真的纠错**：在训练资料上测算术、条件/单位检查的覆盖与纠错率；自然错误和人工注入错误分开。与相同额外生成预算的 Continue 对照，工具/额外 LLM 检查成本全部计入。
4. **冻结后另取新测试题**：这 30 题已解封，之后改方法只能把它们视为已使用资料。下一批 50 个新测试题先检验流程，再按配对方差规划 200+ 题确认；增加真正的多预算采集，之后才检验预算感知与多步控制。
5. **达到信号后补论文证据**：MATH-500、第二个骨干、多种子、配对监督/Verify/预算消融，以及包含标签和控制器成本的学习曲线。当前仅一个 .6B 模型、一个前缀种子、30 道题和固定动作规则，不能证明优于其他所有模型或保证发表。

下一次仍可用**冻结 Qwen3-0.6B + 单张 T4（当前卡约 15GiB 可见显存）**；CPU 即可训练轻量控制器，不需现在申请更大的 GPU。按当前顺序采样速度外推，50 道新训练/校准题×4 次约 4.5–5 GPU 小时，50 道新测试题×2 次约 2.5–3 小时，合计约 **7–8 小时**；更多 baseline、不同预算或特征重算另计。按现有保守运行包络可先预留 **10 美元规划额度**，不是价格承诺或新授权；开跑前核对当日实际价格、账单与余额。没有启动这一轮。

吞吐优化应先小规模验证再推广；本轮没有安装 vLLM，没有声称任何未测得的加速。按新基准若需 100 训练/校准题×4 次，当前单 checkpoint 顺序流程仍约需 9–10 T4 小时，仅为采样经验外推。

## 本地复现

```bash
python -m pip install -e '.[analysis]'
python -m unittest discover -s tests -q
python -m scripts.audit_compare_study \
  --primary artifacts/compare30-20261109/raw \
  --extension artifacts/repeat4-investment-20261109 \
  --parent artifacts/long20-v2-20261109/collection \
  --registry artifacts/compare30-20261109/sealed_registry.json \
  --output outputs/integrity-audit.json
# Use a fresh working copy: plotting writes summary.json in its input.
cp -R artifacts/compare30-20261109/raw outputs/test30-reproduction
python -m scripts.plot_comparison \
  --input outputs/test30-reproduction \
  --secondary artifacts/repeat4-investment-20261109/secondary_choices \
  --training-manifest artifacts/repeat4-investment-20261109/collection/manifest.json \
  --output outputs/test30-figures
python -m voc_controller train \
  --input artifacts/repeat4-investment-20261109/collection \
  --output outputs/repeat4-refit
curl -fL 'https://huggingface.co/datasets/openai/gsm8k/resolve/740312add88f781978c0658806c59bc2815b9866/main/test-00000-of-00001.parquet' \
  -o outputs/gsm8k-test.parquet
python -m scripts.audit_numeric_format \
  --primary artifacts/compare30-20261109/raw \
  --secondary artifacts/repeat4-investment-20261109/secondary_choices \
  --gold-parquet outputs/gsm8k-test.parquet \
  --output outputs/numeric-format-sensitivity.json
python -m scripts.diagnose_saved_values \
  --primary artifacts/compare30-20261109/raw \
  --secondary artifacts/repeat4-investment-20261109/secondary_choices \
  --output outputs/saved-value-diagnostics.json
```

计时依硬件负载变化，标签、动作、准确率和模型参数应复现。CPU refit 仍只读取原训练 collection，绝不读取测试标签。原始归档的 SHA 清单见各 artifact 根目录的 `SHA256SUMS`。
