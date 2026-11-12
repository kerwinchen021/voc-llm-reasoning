# 训练与计算地点履历

正式LoRA控制器训练记录均位于Google Cloud新加坡区域的NVIDIA L4。基础推理LLM始终冻结，微调的是独立控制器的LoRA编码器与动作头（1,216,850参数），并未从头训练Qwen底模。本机Mac CPU用于原型、校准开发、检查和绘图。

| 阶段 | 拟合问题数 | 实际工作 | 云端位置 |
| --- | ---: | --- | --- |
| Joint VoC v2 | 512 | 冻结LLM生成训练数据/特征；回归或核控制器在云端CPU拟合 | asia-southeast1-c，L4 / g2-standard-4 |
| 首轮LoRA控制器 | 512 | 独立LoRA价值编码器和动作头微调 | asia-southeast1-c，L4 / g2-standard-4 |
| StageA | 640 | 配对动作收益LoRA训练＋批次费用校准 | asia-southeast1-c，L4 / g2-standard-4 |
| 本轮Restart-risk | 640 | 多费用权重LoRA训练＋成功率/尾部费用校准 | asia-southeast1-c，L4 / g2-standard-4 |

各阶段数据与评测题数不同，不合并成同一条准确率曲线。美国/欧洲等区域的容量查询或早期推理试跑，与正式LoRA训练记录分别核对。原始核验记录见[TRAINING_HISTORY.json](../artifacts/restart-risk-20261111/TRAINING_HISTORY.json)。

本轮64题与此前32题、128题均为不同的训练划分留出问题。它们还不是官方GSM8K测试集或MATH-500的完整论文确认。
