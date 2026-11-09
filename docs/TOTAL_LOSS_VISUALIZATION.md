# 用实验数据展示推理成本与综合损失

2026-11-09。按用户纠正，当前结果展示只使用实际采样数据，概念图已移出README。
本次没有生成新rollout或启动GPU；从已经完成、封存并审计的实验输出重新计算。

## 三组实验数据分别展示

| 图 | 数据 | 评估模型 | 使用范围 |
| --- | --- | --- | --- |
| 主图 | 原50道独立主测试题，336条动作rollout | 原GainCost及冻结基线，共24策略 | 原主评测 |
| 补充图 | 原100道补充题，642条动作rollout | 完全相同的冻结策略 | 补充分析 |
| 合并图 | 上述150题，978条动作rollout | 完全相同的冻结策略 | 补充合并，不能替代主终点 |
| 另列训练图 | 200个训练题的嵌套CV | 新Crossfit控制器及固定规则 | 训练开发结果，不是新独立测试 |

每个策略点由同一组题目、保存的精确prefix与所选动作结果算出。每合法动作2次采样，先题内平均。
控制器开销的生成tokens计入，已经花费的检查点计一次。指标不是只统计答案长度。

## 原50题独立主评测：实际结果

![原50题独立主评测的全部24个策略](../artifacts/gain-study-20261109/measured-loss-views/primary/measured-heldout-loss-zh.png)

纵轴统一使用原先注册的主评估权重：

`J = (1 − accuracy) + 0.1 × full_generated_tokens / 1024`

越低越好。图中显示`100 × J`，不是准确率。所有24策略用同一个.1，不能用各自的训练λ替换评估权重。
生成tokens是推理成本代理，不等于实际美元账单或完整FLOPs。

### 主50题的实测对照

| 策略 | 完整tokens/题 | 准确率 | 综合损失×100 |
| --- | ---: | ---: | ---: |
| STOP | 483.61 | 65.000% | 39.723 |
| VERIFY_ELSE_STOP | 631.44 | 67.000% | 39.166 |
| CONTINUE_ELSE_STOP | 977.93 | 66.000% | 43.550 |
| RESTART_ELSE_STOP | 1050.22 | 61.000% | 49.256 |
| VoC_GainCost_lambda_0.1 | 1008.09 | 61.000% | 48.845 |
| VoC_GainCost_lambda_0 | 980.90 | 65.000% | 44.579 |

本组最低**样本均值**：`VERIFY_ELSE_STOP`。完整24点均在CSV与图中，没有删除较差或重合策略。

### 补充100题的实测对照

| 策略 | 完整tokens/题 | 准确率 | 综合损失×100 |
| --- | ---: | ---: | ---: |
| STOP | 490.61 | 63.500% | 41.291 |
| VERIFY_ELSE_STOP | 592.38 | 64.500% | 41.285 |
| CONTINUE_ELSE_STOP | 911.16 | 69.500% | 39.398 |
| RESTART_ELSE_STOP | 1017.89 | 70.500% | 39.440 |
| VoC_GainCost_lambda_0.1 | 1004.27 | 70.000% | 39.807 |
| VoC_GainCost_lambda_0 | 953.75 | 71.000% | 38.314 |

本组最低**样本均值**：`VoC_GainCost_lambda_0`。完整24点均在CSV与图中，没有删除较差或重合策略。

### 补充合并150题的实测对照

| 策略 | 完整tokens/题 | 准确率 | 综合损失×100 |
| --- | ---: | ---: | ---: |
| STOP | 488.27 | 64.000% | 40.768 |
| VERIFY_ELSE_STOP | 605.40 | 65.333% | 40.579 |
| CONTINUE_ELSE_STOP | 933.42 | 68.333% | 40.782 |
| RESTART_ELSE_STOP | 1028.67 | 67.333% | 42.712 |
| VoC_GainCost_lambda_0.1 | 1005.54 | 67.000% | 42.820 |
| VoC_GainCost_lambda_0 | 962.80 | 69.000% | 40.402 |

本组最低**样本均值**：`VoC_GainCost_lambda_0`。完整24点均在CSV与图中，没有删除较差或重合策略。

## 这些数据是否证明了U形

原主50题中，固定规则依次为Stop39.723、Verify39.166、Continue43.550、Restart49.256，
可以看到中间点较低的折中。但Stop与Verify间差别很小；该图只画样本均值，不能证明稳定U形或精确最优预算。
原VoC六个λ的点并没有显示出可靠的U形优势；预设λ=.1结果仍然较差。

虚线只连接四个**不同的固定动作规则**，用作阅读辅助，不是同一策略增加预算的响应曲线。
全部24个策略保留原始坐标，重合点不抖动，不作U形拟合或平滑。
不能把Restart的右端上升解释成“同一模型多算就退化”的因果证据。

100题补充和150题合并图也全部给出，未按是否更像U形来选择队列。
这些组别中VoC λ=0的较低均值仍不足以证明显著优势，不能替代原预设λ=.1终点。
统计区间和原前沿见[原结果报告](GAIN_STUDY_RESULTS.md)，其负面主结果保持不变。

[补充100题实测图](../artifacts/gain-study-20261109/measured-loss-views/supplementary/measured-heldout-loss-zh.png) ·
[150题补充合并实测图](../artifacts/gain-study-20261109/measured-loss-views/pooled/measured-heldout-loss-zh.png)

## 新Crossfit控制器的训练验证单独报告

[200题训练侧综合损失图](../artifacts/crossfit-refinement-20261109/total-loss-view/observed-total-loss-zh.png)
来自新Crossfit的嵌套CV。其最低均值为固定Continue，不应与原主50题中固定Verify的结果混为一谈。
这批200题没有提供新的独立测试成绩；最后50个预留题仍未使用。

若下一阶段要检验**同一策略随计算预算变化**的U形，需要固定模型、策略、完整答案预算和评估权重，
预先指定多个推理预算档位，再对相同题目进行配对采样和独立验证。
答案预算可保持4096，扫描额外推理预算；结果未必呈U形，不能反复调权重或挑样本直到出现。
当前没有执行这种新预算扫描，也没有为此新增GPU支出。

## 复现真实独立评测图

沿用[CPU复现环境](CROSSFIT_REFINEMENT_REPRODUCIBILITY.md)。输出目录必须不存在。

```bash
python -m scripts.plot_heldout_total_loss \
  --comparison artifacts/gain-study-20261109/run/comparison \
  --analysis artifacts/gain-study-20261109/analysis-primary/analysis.json \
  --output outputs/heldout-total-loss-reproduced \
  --font-path '/System/Library/Fonts/Supplemental/Arial Unicode.ttf'
```

补充100题分别使用`supplementary-run/comparison`与`analysis-supplementary/analysis.json`。
合并150题先按原合并脚本生成原始副本，再使用对应的`analysis-pooled/analysis.json`；三个队列始终分开。
脚本只读原始文件，重新检查采样、成员、输入哈希与全部24点均值，验证原冻结策略登记的主权重.1，
输出PNG/PDF/SVG、24点CSV和来源哈希JSON。不会改写原rollout、summary、主要终点或模型。

## 历史概念附件

此前人工函数图仅保留作历史记录，已移出当前实验结果展示，不作为实验数据。
训练CV绘图命令现在默认也只生成真实采样点；`--include-concept`只用于明确选择的历史示意复现。
