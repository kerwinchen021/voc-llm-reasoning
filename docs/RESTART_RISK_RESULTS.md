# Restart-risk VoC：64题真实评测与三个控制变量实验

本轮完成了控制器训练及 **64道新题 × 16种配置 = 1,024次请求**。注册主配置 RiskVoC price=0.05 未优于 Fixed512；price=0.2 展现了实际的低费用取舍，但少答对一题。全部结果、失败点和对照均保留，没有达到“同准确率节省40% tokens”或“同tokens提高5个百分点”的确认结论。

## 1. 关键结果与测量口径

| 策略 | 正确题数 / 准确率 | 平均生成tokens | GPU美元/千题 | 平均响应秒 |
| --- | ---: | ---: | ---: | ---: |
| Fixed512（注册参考） | 53/64 · 82.81% | 874.53 | 0.66084 | 22.04 |
| 置信度停止（对照） | 53/64 · 82.81% | 605.56 | 0.62803 | 15.46 |
| RiskVoC 0.2（次要探索点） | 52/64 · 81.25% | 548.27 | 0.48508 | 14.05 |
| RiskVoC 0.05（注册主配置） | 51/64 · 79.69% | 785.41 | 0.81390 | 19.91 |
| Fixed1024 | 54/64 · 84.38% | 1092.81 | 0.98049 | 27.38 |

RiskVoC 0.2 对 Fixed512：**少37.31% tokens、少26.60% GPU费用、快36.25%，52题正确对53题正确**。准确率差为−1.56pp，配对区间[−6.25,+3.13]pp；tokens、费用、时间节省区间分别为[30.14,43.95]%、[13.79,39.80]%、[29.20,42.72]%。这是资源与正确率的取舍，不能称为相同准确率。

置信度停止对照与 Fixed512 都答对53/64：**少30.76% tokens、少4.97% GPU费用、快29.85%**。准确率差的区间为[−4.69,+4.69]pp；费用节省区间[−4.98,14.31]%包含零。它使用新训练的动作头，但事先被列作对照，不能改名包装成新版RiskVoC胜过baseline。相同样本正确数也不证明总体准确率相等。

注册主配置0.05仅答对51/64，较Fixed512少2题；tokens少10.19%、GPU费用反而多23.16%、时间少9.63%。其配对95%区间分别为准确率[−7.81,0]pp、tokens节省[−9.51,29.40]%、费用节省[−59.01,11.77]%、时间节省[−10.02,28.65]%。主结果必须与次要探索点同时报告。

“tokens”计入checkpoint、后续动作生成及最终答案，不只是配置名的推理预算。Fixed512表示256-token检查点后最多追加512推理tokens，再使用共同的最终答案上限；它仍是同一个Qwen3-0.6B。GPU费用按批次实际占用时长与固定区域GPU目录单价计算，并分摊到请求；编码器、规划、工具与答案生成期间的GPU占用均计入。CPU/内存目录成本另有原始列。单题响应时间包含共享批次等待，绝不除以8。tokens、GPU美元、响应时间不是同一指标。

## 2. 实验①：相同准确率，分别最小化三种资源

比较六个正费用权重的RiskVoC配置与**全部十个对照**的样本混合前沿。混合指在请求间按固定比例选择已测策略，权重不读取题目答案；混合线上的点是估计，不是新跑出的观测。

| 准确率目标 | tokens节省 | GPU费用节省 | 时间节省 |
| --- | ---: | ---: | ---: |
| 80% | 0.18% | 2.20% | −1.68%（更慢） |
| 82.8125%（Fixed512） | 新RiskVoC不可达 | 新RiskVoC不可达 | 新RiskVoC不可达 |

80%对应的均值：491.24对492.13 tokens，$0.47398对$0.48465/千题，12.57对12.36秒。不同资源列分别求最小值，未声称同一策略同时达到三项最小值。80%目标仅70.85%的bootstrap重采样中双方可达，不能丢弃不可达样本后给出无条件95%置信区间。

另在次要探索的81.25%目标，RiskVoC费用最小值比全部对照混合前沿低11.54%，但区间[−11.32,28.65]%包含零；tokens反而多1.05%、时间多2.27%。这是局部费用优势，不能说所有资源都更优。

![相同准确率的tokens、费用与时间](../artifacts/restart-risk-20261111/token-figures/experiment-1-equal-accuracy-tokens.png)

## 3. 实验②：相同资源预算，最多能达到多少准确率

| 共同上限 | RiskVoC前沿 | 全部对照前沿 | 准确率差 |
| --- | ---: | ---: | ---: |
| Fixed512平均tokens：874.53 | 81.25% | 83.68% | −2.43pp |
| Fixed512 GPU费用：$0.66084/千题 | 81.25% | 82.96% | −1.71pp |
| Fixed512平均响应：22.04秒 | 81.25% | 83.67% | −2.42pp |

同tokens的差异区间[−4.97,+1.56]pp；同费用[−5.54,+2.62]pp，均未支持新版普遍占优。次要探索的低费用上限$0.48508/千题处，RiskVoC为81.25%，全部对照前沿约80.01%，差+1.24pp；重采样双方可达率59.81%，不能作为可靠的+1.24pp总体增益。所有六个候选点的比较都保存在JSON中，未只输出这个正点。

![相同tokens、费用和时间下的准确率](../artifacts/restart-risk-20261111/token-figures/experiment-2-equal-token-budget.png)

## 4. 实验③：tokens–accuracy关系、测量费用等高线与最优前沿

一套冻结Qwen3-0.6B下测量五个固定推理预算与六个正费用权重。固定1024和1536均答对54/64，后者平均1210 tokens高于前者1092.81，却未多答对题，提示这段预算存在样本上的收益饱和。点并非严格单调，不能预设更多tokens一定更准确。

图左采用有界log-token二次拟合及配对block区间。留一配置预测MSE/常数预测MSE：固定预算0.790，RiskVoC1.341。RiskVoC曲线预测甚至弱于常数，当前没有可靠的幂律、固定比例或跨模型共同规律。只有一个基础模型，不能推导跨模型缩放定律。

图右蓝色线为**测得的GPU美元/千题**在tokens–accuracy观测凸包内的分段线性插值。相同坐标若有不同美元费用，仅插值面取最便宜观测，原始16个标记仍保留。灰色区域无数据支持。等高线依赖插值假设，尚未识别出一个由tokens和accuracy唯一决定的物理费用函数，弯折也不代表被独立测量的连续规律。没有人为损失函数、强制U形或凸包外外推。

红线是**全部策略的样本token–accuracy混合前沿**，节点为RiskVoC0.4、置信度停止对照、Fixed1024。它包含baseline，并非全由新模型组成；也不是GPU美元最优线。等高线密集程度只反映插值面的梯度与绘图间距，不能直接定义最优策略。真正的最优选择是给定约束后在可行前沿上求解，且限于已测策略集合。

![tokens–accuracy拟合、测量费用等高线与前沿](../artifacts/restart-risk-20261111/token-figures/experiment-3-token-accuracy-contours.png)

费用和时间共同约束的旧版第三视角仍保留：在Fixed512的$0.66084/千题和22.04秒共同上限下，RiskVoC81.25%对baseline82.96%，差−1.71pp。见[共同预算图](../artifacts/restart-risk-20261111/figures/experiment-3-joint-resources.png)。

## 5. batch=8、全部fallback与重启长尾

新旧LoRA动作头共用一次batch特征前向，控制器仍单独收费。主配置和0.2配置均为0/8批次全部reference，已实际改变动作，未通过去掉fallback标记掩盖相同行为。主配置选择STOP28、CONTINUE128七次、CONTINUE1536十六次、VERIFY七次、RESTART六次；0.2选择STOP45、CONTINUE128九次、RESTART十次。

主配置每千题编码器+CPU规划占用的GPU费用约$0.00514，checkpoint约$0.15564，动作和记账残差约$0.65311，合计$0.81390。主要问题仍是后续动作的批次执行成本，而不是小控制器本身：tokens较少也可能因动作分组和长尾而付出更高GPU占用。0.2减少了长continuation，动作残差降至约$0.32469。

与同price的NoTail对照相比，主配置同为51/64，费用低11.00%（区间[−4.23,29.96]%）、时间少4.71%（区间[−2.91,14.26]%）；长continuation从19次降为16次，重启仍为6次。不能认定差异已显著或所有长尾都解决。已选重启的token上界覆盖为主配置6/6、0.2为10/10；主配置批次wall上界覆盖8/8。样本较小且带动作选择，不能宣称普遍覆盖保证。主配置最慢批次55.78秒，并未优于NoTail的55.39秒。

![16个配置的实测费用与延迟分解](../artifacts/restart-risk-20261111/figures/batch8-resource-breakdown.png)

## 6. 训练、评测与核验

- 云端：Google Cloud `asia-southeast1-c`，NVIDIA L4，`g2-standard-4`，vLLM0.11.2。正式LoRA训练历史均在这一位置；本机Mac CPU负责原型、开发、核验和绘图。完整[训练履历](TRAINING_HISTORY.md)。
- 冻结回答模型：Qwen3-0.6B，revision `c1899de289a04d12100db370d81485cdf75e47ca`，FP16推理。微调独立控制器的q/v LoRA与动作头，共1,216,850参数，非重新训练底模。
- 640个缓存拟合问题；四个问题级留出fold加一次全量拟合，各4epochs；多费用权重的收益学习、成功率校准及成对费用/尾部校准。校准和训练选择仍非完整nested验证，软效用也没有硬性质量或成本保证。
- 新64题与所有历史拟合/评测ID隔离，来自GSM8K官方训练划分留出集；不是官方测试集或MATH-500。与旧32/128题不同，不跨cohort拼接准确率。
- 同八个问题block、每配置一次serving repeat；10,000次共同block重采样描述不确定性。混合前沿和次要操作点属探索分析，未做独立确认或多重比较校正。
- 实际GPU源代码`edd4a366c5090c91e102405bf4bed5f01294a8fb`；模型和因果选择先在`ced1f4f02a2946b634100b14ca8e6a2fb20c0d2e`推送，再导入完整新题结果。121个原始文件、1024个评分、选择重放及训练权重复现检查均通过。
- 基线包括五个固定预算、FixedVerify512、旧LoRA共享编码器、置信度停止、accuracy-only RiskVoC和NoTail，共十个。**没有完成Knowing When to Quit或CoT2-Meta的忠实复现**，不能宣称胜过这些论文。

## 7. 全部16个实测配置

| 原始配置名 | 正确题数 / 准确率 | 平均生成tokens | GPU美元/千题 | 平均响应秒 |
| --- | ---: | ---: | ---: | ---: |
| ConfidenceStop80_batch_8 | 53/64 · 82.81% | 605.56 | 0.62803 | 15.46 |
| FixedVerify512_batch_8 | 51/64 · 79.69% | 862.89 | 0.66964 | 21.72 |
| Fixed_0_batch_8 | 51/64 · 79.69% | 479.53 | 0.46872 | 12.02 |
| Fixed_1024_batch_8 | 54/64 · 84.38% | 1092.81 | 0.98049 | 27.38 |
| Fixed_128_batch_8 | 49/64 · 76.56% | 615.03 | 0.60599 | 15.48 |
| Fixed_1536_batch_8 | 54/64 · 84.38% | 1210.00 | 1.20432 | 30.24 |
| Fixed_512_batch_8 | 53/64 · 82.81% | 874.53 | 0.66084 | 22.04 |
| PriorLoRA_budgeted_1_batch_8 | 53/64 · 82.81% | 818.97 | 0.69761 | 20.85 |
| RiskVoC_NoTailSelected_batch_8 | 51/64 · 79.69% | 828.14 | 0.91452 | 20.90 |
| RiskVoC_price_0.025_batch_8 | 52/64 · 81.25% | 940.72 | 1.01262 | 23.74 |
| RiskVoC_price_0.05_batch_8 | 51/64 · 79.69% | 785.41 | 0.81390 | 19.91 |
| RiskVoC_price_0.1_batch_8 | 52/64 · 81.25% | 603.97 | 0.55108 | 15.42 |
| RiskVoC_price_0.2_batch_8 | 52/64 · 81.25% | 548.27 | 0.48508 | 14.05 |
| RiskVoC_price_0.4_batch_8 | 51/64 · 79.69% | 476.98 | 0.47121 | 12.20 |
| RiskVoC_price_0.8_batch_8 | 51/64 · 79.69% | 479.53 | 0.47395 | 12.27 |
| RiskVoC_price_0_batch_8 | 52/64 · 81.25% | 1087.41 | 1.11444 | 27.40 |

## 8. 数据、全部图与复现入口

[全16点CSV](../artifacts/restart-risk-20261111/figures/measurements.csv) · [三个实验旧版表格](../artifacts/restart-risk-20261111/tables/three-experiment-summary.md) · [同准确率三资源CSV](../artifacts/restart-risk-20261111/token-tables/equal-accuracy.csv) · [同tokens CSV](../artifacts/restart-risk-20261111/token-tables/equal-token-budget.csv) · [全部同样本准确率配对CSV](../artifacts/restart-risk-20261111/token-tables/measured-equal-accuracy-pairs.csv) · [全部操作点对比与区间](../artifacts/restart-risk-20261111/OPERATING_POINT_CONTRASTS.json) · [tokens分析](../artifacts/restart-risk-20261111/TOKEN_EXPERIMENTS.json)。

共十组图，每组PNG/SVG/PDF：上述三张token图，以及[全部点](../artifacts/restart-risk-20261111/figures/all-measured-configurations.png)、[同准确率美元/时间](../artifacts/restart-risk-20261111/figures/experiment-1-equal-accuracy.png)、[同费用/时间](../artifacts/restart-risk-20261111/figures/experiment-2-equal-budget.png)、[共同预算](../artifacts/restart-risk-20261111/figures/experiment-3-joint-resources.png)、[注册主对比区间](../artifacts/restart-risk-20261111/figures/primary-contrast-intervals.png)、[费用/时间关系拟合](../artifacts/restart-risk-20261111/figures/controlled-slice-fits.png)、[batch8分解](../artifacts/restart-risk-20261111/figures/batch8-resource-breakdown.png)。所有标记均来自同一轮实测，无抖动增点或删去不利配置。

```bash
python -m scripts.audit_restart_risk --root artifacts/restart-risk-20261111/run \
  --choice-seal ced1f4f02a2946b634100b14ca8e6a2fb20c0d2e \
  --official outputs/pinned-gsm8k/train.parquet --output artifacts/restart-risk-20261111/AUDIT.json
python -m scripts.validate_restart_risk_exports --visual-qa-confirmed
python -m unittest discover -s tests -q
```

`--visual-qa-confirmed`应只在人工或图像检查全部十张PNG后使用。分析入口为`scripts/analyze_restart_risk.py`、`scripts/analyze_token_tradeoff.py`、`scripts/compare_risk_operating_points.py`；绘图入口为`scripts/plot_joint_v2.py`和`scripts/plot_token_tradeoff.py`，参数见各脚本`--help`。本地252项单元检查通过，十组图的30个PNG/SVG/PDF及所有CSV已校验。原始数据和导出哈希见[AUDIT](../artifacts/restart-risk-20261111/AUDIT.json)、[RESULTS_VALIDATION](../artifacts/restart-risk-20261111/RESULTS_VALIDATION.json)。

## 9. 费用与资源关闭

本轮已停止GPU，保守新增费用**$3.77717 < $4**，累计保守规划费用**$61.13170**，低于追加授权后的$61.35453上限。累计额继承此前所有阶段，并非仍停留在旧$45或$55上限。这是带储存/网络/停机预留的规划估计，不是Google账单或已核实的优惠券余额。单次allocation时长10,398秒，包含训练、评测、闲置及连接恢复等待；并未从预算中删除闲置。

远端实验退出码0。下载连接中断后重新取回完整归档并匹配原远端SHA，保留原失败/部分下载证据，没有重跑或修改结果。[归档恢复证据](../artifacts/restart-risk-20261111/TRANSPORT_RECOVERY.json) · [关闭账目](../artifacts/restart-risk-20261111/FINAL_ALLOCATION.json)。完整结果先推送于`4e75def`，随后已删除本轮临时VM、100GB磁盘和复制镜像，核实运行实例与未完成操作均为0。[资源清理核验](../artifacts/restart-risk-20261111/CLEANUP_VERIFIED.json)。原有两个停止VM及其磁盘保留，旧磁盘仍可能有储存费用。

## 10. 下一步改进优先级

当前最值得保留的实用策略是置信度停止：同53/64样本正确率明显减少tokens和等待。新版下一步应以这个强对照为默认策略，仅在预测的额外正确率收益足以抵消费用时才启用继续、验证或重启；重点学习“相对默认动作的收益”，对高不确定性和长尾重启保守处理，并在batch调度层比较相容动作组的成本。

先利用已保存的动作结果做问题级离线验证与消融，再用独立官方测试题确认。若要论文级跨模型关系，需要增加底模大小、预算档位、独立问题和serving重复，检验样本外预测误差。当前未授权新GPU或下一轮预算，因此这里不会再启动训练。不能通过拟合、挑点或调整等高线形状制造目标的40%/5pp结论。
