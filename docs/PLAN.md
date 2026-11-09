# Course project 开发计划

目标是先得到能运行、能比较的实验，再逐步完成 proposal 的研究内容。
已完成两轮真实模型 20 题开发实验，以及本地准确率—成本曲线分析；尚未完成独立测试。
后续以 [面向论文的研究计划](TRADEOFF_RESEARCH_PLAN.md) 为准；以下保留最初的三阶段安排。
本分支的实现、范围与算力交接见 [Panfeng 工作记录](PANFENG_PROGRESS.md)。

## 三人分工

- **Wenhe Ma：** 模型、数据、固定预算 baseline 与动作执行。
- **Panfeng Jiang：** 配对 rollouts、动作价值标签与 VoC Controller。
- **Zhuowei Chen：** 另外两类 baseline、评分、结果比较与消融。

每人负责自己的代码和实验，三人共同完成集成、报告和 presentation。
这是一份建议分工，可以按个人优势互换。

## 阶段 1：跑通 baseline

固定一个模型，先运行一道题，再跑少量 GSM8K 训练题的三档预算实验。
抽查答案评分，得到一张包含准确率、token 数和耗时的结果表。

## 阶段 2：跑通 Controller

先实现 STOP / CONTINUE，从同一推理前缀重复采样，构造成本敏感的动作价值标签。
训练一个简单的 Controller，使用 value regression 和 within-prefix ranking，
加入剩余预算特征与不确定性校准，再与固定预算 baseline 比较。

## 阶段 3：完成对照与报告

补上有意义的 VERIFY 检查、RESTART 动作和另外两类 baseline。
在 held-out GSM8K、MATH-500 上报告准确率与总成本、action-value calibration、
oracle regret，以及验证、反事实训练、预算感知三项消融。

先做能跑通的简单实现；元认知对照的简化范围和未完成项要在报告中写清楚。
正式评估前统一模型、评分和成本口径，参数在训练/验证数据上确定。

完整研究范围见[proposal 对齐表](PROPOSAL_ALIGNMENT.md)，快速上手见[README](../README.md)。
