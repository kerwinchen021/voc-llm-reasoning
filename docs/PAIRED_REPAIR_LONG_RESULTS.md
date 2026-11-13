# 条件纠错/误伤LoRA：完整长动作重训与筛选结果

回答Qwen3-0.6B冻结，独立控制器1,216,850参数；1024道拟合题。短动作和长动作两个版本分别训练四折及最终模型，各4epochs，共10份独立训练权重。恢复区间复用已有五个短动作模型，仅新增五个长动作模型。

长动作固定标签银行768条已完整保存（父区间720＋恢复48）；与原1792条合为2560条实际记录。另有父区间被中断、未完整持久化的在途请求，其整个运行时间计入分配账本，不将重试当作额外独立配对样本。没有根据正确率重采样或丢弃错误答案。

| 完整回合 | 同tokens开发差值 | 训练选择price | 工程门槛 |
| --- | ---: | ---: | --- |
| 三动作 | -1.7578pp | 0.015 | 未通过 |
| 四动作 | -1.7633pp | 0.025 | 未通过 |

四动作选定点的训练MC准确率为79.102%，Fixed512为78.711%；但完整生成tokens为1103.38对868.82，**多27.00% tokens**。这不是成本有效改进。

![两个完整回合的所有控制和价格](../artifacts/repair-long-rescue-20261113/development/repair-development.png)

## 两项额外CPU检查

| 检查 | 结果 |
| --- | --- |
| 固定旧STOP锚点／round-short | 同tokens差值 -2.7284pp，未通过 |
| 固定旧STOP锚点／round-long | 同tokens差值 -1.7943pp，未通过 |
| 四动作同质量token筛选 | 相对完整控制前沿多37.29% tokens，未达到节省15%门槛 |

STOP锚点比较包括两个完整父模型的控制和原始价格；四动作同质量筛选包括两个控制银行与旧短动作价格。它们的对照集合与原始门槛略有不同，不能把差值直接当作同一参照下的改善。所有筛选都保留失败结果，没有修改原始+2pp门槛，也没有使用新的正式test答案。

## 审计与预算

- 10份模型的张量、可移植头、折归属、全部OOF/最终预测和选择均复核通过；新长动作最大预测数值差6.82e-13。没有重跑完整GPU编码器/优化器。
- 768条长动作的官方parquet评分、完整token账本、前缀/预算/seed与引擎轨迹全部复核通过；完整最终输入与训练期间只读快照的五个文件逐字节一致。594份交付源码/输入与执行Git版本f9c859f一致。
- 本恢复区间分配1811秒，新增保守规划0.85336美元，累计闭账**77.42589美元**。GPU已停止；不是发票或优惠券余额。
- 两个版本都未通过开发门槛，本阶段没有进入资源校准、计时或新的正式test，不能给新模型编造三实验收益。独立三实验最新实测仍是Dense64×35配置的结果。

剩余额度将用于对之前探索性联合price0.12及固定相邻配置的独立确认，保持旧模型/费用模型冻结并保留全部15个原对照。最多64道真正未使用的新题，规模只依赖计时，累计上限仍80美元。详见[独立确认协议](FROZEN_DENSE_CONFIRMATION_PROTOCOL.md)。

[全部开发点CSV](../artifacts/repair-long-rescue-20261113/development/operating-points.csv) · [模型审计](../artifacts/repair-long-rescue-20261113/TRAINING_AUDIT.json) · [768条标签审计](../artifacts/repair-long-rescue-20261113/LONG_LABEL_AUDIT.json) · [输入快照一致性](../artifacts/repair-long-rescue-20261113/TRAINING_SNAPSHOT_MATCH.json) · [STOP锚点全结果](../artifacts/repair-stop-anchor-20261113/run/PROBE.json) · [同质量筛选](../artifacts/isoaccuracy-qualification-20261113/QUALIFICATION.json) · [闭账](../artifacts/repair-long-rescue-20261113/FINAL_ALLOCATION.json)。
