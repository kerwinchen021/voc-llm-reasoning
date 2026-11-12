# 训练与计算地点履历

2026-11-12。正式LoRA控制器训练记录均位于Google Cloud新加坡区域的NVIDIA L4。基础推理LLM始终冻结，微调的是独立控制器的LoRA编码器与动作头（1,216,850参数），并未从头训练Qwen底模。本机Mac CPU用于原型、校准开发、检查和绘图。Advantage A64/B64冻结既有LoRA；后续STOP收益阶段重新训练独立控制器，开发验证未通过门槛。

| 阶段 | 拟合问题数 | 实际工作 | 云端位置 |
| --- | ---: | --- | --- |
| Joint VoC v2 | 512 | 冻结LLM生成训练数据/特征；回归或核控制器在云端CPU拟合 | asia-southeast1-c，L4 / g2-standard-4 |
| 首轮LoRA控制器 | 512 | 独立LoRA价值编码器和动作头微调 | asia-southeast1-c，L4 / g2-standard-4 |
| StageA | 640 | 配对动作收益LoRA训练＋批次费用校准 | asia-southeast1-c，L4 / g2-standard-4 |
| 本轮Restart-risk | 640 | 多费用权重LoRA训练＋成功率/尾部费用校准 | asia-southeast1-c，L4 / g2-standard-4 |
| Advantage A64 | 640旧题＋256新题 | L4生成3072次新动作试验/提取特征；云端CPU拟合8种收益头并选择full_ridge1000；既有LoRA不变 | asia-southeast1-c，L4 / g2-standard-4 |
| Advantage B64复核 | 不增加训练数据、不训练 | 相同冻结模型在另外64道官方test题上复核全部22策略 | asia-southeast1-c，L4 / g2-standard-4 |
| A64之后的本地开发 | 复用拟合数据 | Mac CPU拟合8个收益权重、5个阶段成本、8个非线性/排序、8个纠错/伤害、1个平均收益及2个可信度收缩设置；全部未通过门槛、未部署 | 本机CPU，无新GPU训练 |
| STOP收益LoRA | 640旧题＋256新题 | 四折832题拟合/64题留出＋最终896题，五个模型各4epochs；相对STOP损失，训练总17.2分钟；开发门槛未通过 | asia-southeast1-c，L4 / g2-standard-4 |

各阶段数据与评测题数不同，不合并成同一条准确率曲线。美国/欧洲等区域的容量查询或早期推理试跑，与正式LoRA训练记录分别核对。原五个正式训练阶段的provider位置/分配证明见[TRAINING_HISTORY.json](../artifacts/advantage-voc-20261112/TRAINING_HISTORY.json)。B64只评测；新STOP收益阶段才是后续实际训练，provider分配/费用见[FINAL_ALLOCATION.json](../artifacts/stop-gain-lora-20261112/FINAL_ALLOCATION.json)，五模型及权重复核见[TRAINING_AUDIT.json](../artifacts/stop-gain-lora-20261112/TRAINING_AUDIT.json)。

Restart-risk的64题与此前32题、128题来自不同的训练划分留出问题。最新Advantage A64/B64改用官方GSM8K test中的两个互不重叠子集；它们仍不是完整GSM8K或MATH-500的论文确认。
