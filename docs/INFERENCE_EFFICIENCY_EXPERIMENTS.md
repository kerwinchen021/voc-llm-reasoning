# 三组推理效率比较与图形设计

2026-11-10，B/C尚未解封时，根据用户的新要求登记。
原150题主终点、50题补充、所有模型和策略选择不变；本页增加描述性分析。

## 研究问题

控制器预测同一推理前缀下继续计算的正确率增益和边际成本，然后选择下一次计算。
训练数据获取/CPU拟合属于一次性投入，推理成本包括前缀、完整答案和控制开销。
收益必须通过相同准确率或相同资源预算比较，不能仅以少用tokens证明控制器更好。

## 从Chinchilla借鉴的实验组织

[Training Compute-Optimal Large Language Models §3、图3–4](https://arxiv.org/html/2203.15556#S3)
分别使用固定模型规模改变训练量、固定FLOPs切片和参数化损失曲面估计最佳资源分配。
我们借鉴受控切片、完整表面和最优轨迹互相核对的做法，研究推理时控制。
这里的三个比较是本项目的设计，不宣称与原论文的三个估计方法逐项等同。

## 实验一：固定准确率，比较所需资源

对策略集合S，定义达到至少a准确率的最低平均资源：

$$R_S^*(a)=\min_w\sum_i w_iR_i,
\quad w_i\ge0,\quad\sum_iw_i=1,\quad\sum_iw_iA_i\ge a.$$

横轴为目标准确率，纵轴分别为tokens、每题GPU美元或完整响应时间。
相对baseline的节省为 `100×(1−R_VoC*(a)/R_baseline*(a))`。
60%、70%、80%是既定报告目标；不可达目标保留N/A。
低于同质量baseline才表示节省，牺牲准确率的直接成本下降不归入这个指标。

## 实验二：固定费用或时间，比较准确率

$$A_S^*(r)=\max_w\sum_iw_iA_i,
\quad w_i\ge0,\quad\sum_iw_i=1,\quad\sum_iw_iR_i\le r.$$

横轴为资源上限，纵轴为最佳可达到的样本准确率。
优势为 `100×(A_VoC*(r)−A_baseline*(r))` 个百分点。
另外保留冻结的lambda=.1真实策略点，在它的实测成本处比较baseline包络，
防止只展示扫描价格后最好看的点。

## 实验三：费用与时间共同变化

$$A_S^*(c,l)=\max_w\sum_iw_iA_i,
\quad w_i\ge0,\quad\sum_iw_i=1,\quad
\sum_iw_iC_i\le c,\quad\sum_iw_iL_i\le l.$$

在美元–响应时间平面画准确率等高线，分别展示VoC集合、固定策略集合及其差距。
分别输出仅0.6B相同底座的比较和包含已测其他底座的比较，避免混淆控制方法与模型规模。
保留每个实际配置的位置、模型大小、推理档位和batch大小。
再配合[tokens–accuracy预算包络](MEASURED_COST_LATENCY_PROTOCOL.md)，
展示蓝色费用曲线、红色已测集合最优轨迹和真实VoC标记。
同时优化两个资源时通常得到一组Pareto选择；没有额外约束就不存在唯一最佳策略。

费用C与响应时间L分别测量。对单GPU，同批费用可以按题分摊，响应延迟保持每题实际
完成时间。不同模型或batch的相同tokens不要求费用/延迟相同。
这里只使用已测范围内的经验可行集合；稀疏数据不足以验证Chinchilla式幂律或强制U形。

## Baseline和统计边界

B/C包含四个固定预算、confidence stopping、同数据budget-blind和VoC的全部冻结档位。
lambda=0另标为**相同预测头的accuracy-only控制消融**，用于检查显式成本项的作用。
保留其全部四个硬预算，并保留cost-aware家族的全部正价格/硬预算组合；
这些家族恰好覆盖所有冻结策略，不能用单个昂贵accuracy-only点弱化对照。
它不是Knowing When to Quit或CoT2-Meta的实现。
完整预算选型D保留原VoC作为额外baseline，所有比较仍标为secondary。

`compare_budget_efficiency.py`以同一组题目均值重算前沿；在固定目标及lambda=.1处，
使用20,000次seed42配对按题bootstrap。任何不可行重采样都会保留并抑制无条件区间。
区间是逐点描述性结果，没有扫描多种策略后的同时覆盖或选择后推断保证。
价格扫点已经冻结，不会根据B/C表现挑选新的模型或权重。

图中实际配置为散点，线段为与题目无关的随机策略混合的期望参考。
混合权重由当前样本估计，不能冒充新的独立评测或已部署控制器。
物理费用/延迟资源网格是独立开发题集；它与B/C的独立主评测分别报告。
资源网格批块不足时只给点估计及准确率区间，不制造精确的费用/延迟置信带。

最终交付`equal-accuracy`、`equal-resources`、`joint-resources`和原预算包络图，
同时保存全部配置、失败阶段、JSON/CSV与PNG/PDF/SVG。
只有实测的同质量资源节省或同资源准确率增益才能填写“比baseline好多少”。

## Proposal两篇论文的可比性复核

[Knowing When to Quit §6.1](https://arxiv.org/html/2604.18419v5#S6.SS1)
允许动态拒答，主要比较未拒答部分的selective accuracy。其GSM8K在10%拒答时约92%；
不能直接与本项目全题准确率相减。作者提供[官方实现](https://github.com/HenDav/mid-gen-abs)。
相同checkpoint的confidence baseline不能冒充逐token hidden-state probe。

[CoT2-Meta §3、附录E](https://arxiv.org/html/2603.28135v1#S3)
包含多分支搜索和在线过程评估，并已讨论成本效率。主表默认Claude-4.5，GSM8K
98.6对ReST-MCTS97.5，差约1.1个百分点；这是原论文内部比较。
我们的单次SelfAssess不是该多步搜索框架。

目前两篇对应的公平头对头差距均为**未测量**。后续需固定同一底座、题集、输出额度、
评分和总资源账本；有拒答时另报coverage与全题结果；全部oracle/control/fallback
调用都计入成本。由此才能支持相对这两篇方法的实证优势。


## 应用结果：2026-11-10

上述三组视图已实际应用于B150/C50，以及单独的E24题物理资源网格。
E完整选择先推送f7bc358，再解封1008条请求；42配置的官方评分、冻结模型、计时、价格及prefix差异审计通过。
[实际美元/时间结果](MEASURED_COST_LATENCY_RESULTS.md)包含相同准确率的资源节省、同资源准确率差距、
相同0.6B与跨基座联合曲面，以及tokens–accuracy蓝色预算包络/红色最优混合参考。
成本与时间图保留全部观测，使用明确的对数资源刻度；没有改变指标、拟合U形或删除负优势。
E当前VoC物理测量仅覆盖两个冻结λ=.1控制器，不冒充全部价格档位或proposal论文复现。
