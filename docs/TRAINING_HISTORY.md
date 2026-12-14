# 训练与计算地点履历

更新至2026-11-13。正式LoRA控制器训练记录均位于Google Cloud新加坡区域的NVIDIA L4。基础推理LLM始终冻结，微调的是独立控制器的LoRA编码器与动作头（1,216,850参数），并未从头训练Qwen底模。本机Mac CPU用于原型、校准开发、检查和绘图。Advantage A64/B64和Dense Stop冻结既有LoRA；STOP收益与条件纠错/误伤阶段则重新训练独立控制器。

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
| Dense Stop四次配对 | 896旧题＋128新题 | L4生成1792次动作请求；云端CPU拟合2类残差收益头，冻结旧LoRA。32题资源校准、8题计时、独立64题×35配置正式评测完成；本机独立重拟合18份JSON | asia-southeast1-c，L4 / g2-standard-4；本机CPU审计 |
| 条件纠错/误伤LoRA | 896旧题＋128新题 | 复用384道旧题真实2次配对和128道新题4次配对，另512旧聚合题不捏造联合事件。四折992题拟合/32题留出＋最终1024题，每模型4epochs；两个版本各五模型均完成，同tokens开发差值约−1.76pp；没有进入新独立测试 | asia-southeast1-c，L4 / g2-standard-4 |

各阶段数据与评测题数不同，不合并成同一条准确率曲线。美国/欧洲等区域的容量查询或早期推理试跑，与正式LoRA训练记录分别核对。原五个正式训练阶段的provider位置/分配证明见[TRAINING_HISTORY.json](../artifacts/advantage-voc-20261112/TRAINING_HISTORY.json)。B64只评测；新STOP收益阶段才是后续实际训练，provider分配/费用见[FINAL_ALLOCATION.json](../artifacts/stop-gain-lora-20261112/FINAL_ALLOCATION.json)，五模型及权重复核见[TRAINING_AUDIT.json](../artifacts/stop-gain-lora-20261112/TRAINING_AUDIT.json)。

Restart-risk的64题与此前32题、128题来自不同的训练划分留出问题。最新Advantage A64/B64改用官方GSM8K test中的两个互不重叠子集；它们仍不是完整GSM8K或MATH-500的论文确认。

Dense Stop又使用独立64道官方test问题，按问题ID与归一化题文排除既有记录。其主设置少答对2题；探索性联合price0.12与Fixed512都为48/64，省21.08% tokens、20.16%响应时间，但准确率差区间很宽。[完整结果](DENSE_STOP_RESULTS.md)、[第一闭账](../artifacts/dense-stop-20261113/FINAL_ALLOCATION.json)与[新LoRA固定协议](PAIRED_REPAIR_PREPARATION.md)分别保留。本轮累计保守上限80美元；各阶段不能拼成同一独立确认样本。

2026-11-13补充：长动作银行768条在两个GPU区间保存（720＋48），原14上下文/128题1792条与其合为2560条。两份完整四折/最终LoRA回合共10模型，均未通过开发门槛；固定STOP锚点和同质量15%token筛选也未通过。[完整长动作结果](PAIRED_REPAIR_LONG_RESULTS.md)。前三个区间累计保守规划闭账77.425891美元。第四区间已启动冻结旧joint0.12的独立确认：同一新加坡L4，497.79秒训练侧计时按固定规则锁定64道全新test题×19配置，既有权重与策略不变、没有新训练/校准。该旧策略复测不能当作新LoRA的效果；累计80美元保护继续生效。

第四区间已完整结束：冻结旧joint0.12，64道全新官方test题×19配置、1216次请求，零运行错误，无新训练/校准。模型/选择在1d24c86474bb75fc9e1205036331d064cd63e4a0推送后才打开答案。主设置51/64 vs Fixed512 52/64；token0.04预先次要设置54/64。累计保守规划79.536725美元，GPU停止；不是发票或优惠券余额。[完整确认结果](FROZEN_DENSE_CONFIRMATION_RESULTS.md)。
