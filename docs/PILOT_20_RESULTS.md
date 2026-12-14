# 20 题 GPU 试跑结果（2026-11-08）

已在 **us-east4-a 的单张 NVIDIA Tesla T4 Spot GPU** 上完成真实采样和轻量控制器训练。GPU 实例已停止，临时 Router/NAT 已删除。原始结果、模型和报告已保存在本分支的 [artifacts/smoke20-20261108](../artifacts/smoke20-20261108/)。本次打通了端到端流程，**尚未证明 VoC 改善准确率–成本权衡**。

## 本次实际配置与完整性

- 冻结模型：Qwen/Qwen3-0.6B，revision `c1899de289a04d12100db370d81485cdf75e47ca`。
- Transformers 4.57.6，PyTorch 2.9.1+cu129，CUDA 推理；本次实际 dtype 为 bfloat16。
- GSM8K train 中 seed=42 选择的 20 道题；按题目文本哈希划分为 13 题训练、7 题验证。
- 每题一个 256-token checkpoint，剩余预算 768，动作推理 allowance 512、答案 allowance 128，重复 2 次。
- 20 个状态，120 条配对 rollout；20 道题全部完成，checkpoint/rollout 运行错误均为 0，退出码为 0。
- 采样用时 **2,536.70 秒（42.28 分钟）**；前缀 5,120 tokens、动作 rollout 51,830 tokens，共 **56,950 生成 tokens**，约 22.45 tokens/s。此时长不含开机、安装、下载和较早的失败尝试。
- 本地重新检查了完整状态/动作/repeat 配对、题目划分、控制器输入 SHA-256，并在 macOS CPU 上复现训练报告；数值差在 1e-12 容差内。

此前三 checkpoint 的原配置首题耗时约 7 分钟，产生 18 条 rollout；在第二题部分完成时主动中断，保留累计 23 条 rollout、4 个状态。随后按实测时长缩小到上述单 checkpoint 配置。原配置数据为 interrupted，**没有混入本次 20 题训练**，完整原始归档仍保存在本地及 Cloud Shell。

## 动作结果

每个动作的 40 次尝试来自同样的 20 道题、每题两次重复，不是 40 个独立问题。下表为开发集诊断；未执行独立在线测试或正式 baseline 对比。

| 动作 | 尝试 | 正确 | 正确率 | 无法评分的答案 | 平均新增生成 tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| STOP | 40 | 12 | 30.0% | 26 | 117.275 |
| CONTINUE | 40 | 9 | 22.5% | 31 | 543.700 |
| RESTART | 40 | 8 | 20.0% | 31 | 634.775 |
| VERIFY | 0 | — | — | — | — |

新增 tokens 不包括各题共享的 256-token checkpoint。完整策略成本还必须计入前缀、prefill、工具和控制器开销；离线收集全部动作的训练成本也不能当成单次策略推理成本。

**答案格式/预算是当前主要问题。** 120 条输出中 88 条为 invalid_answer，89 条达到 128-token 答案上限。检查原始输出可见，关闭 thinking 后模型仍在答案阶段展开长篇解释，常在最终 boxed 数字出现前被截断。所有无法评分的答案均计错，没有从推理里挑选“碰巧正确”的数字。因此这轮较低分数不足以单独说明模型不会解题，也不能据此认定继续计算没有价值。

**VERIFY 覆盖为零。** 当前检查器只接受独立一行的纯有理数算式。256-token 前缀里没有满足此限制的等式，工具从未触发；这轮不能验证 VERIFY 的收益或其消融。

## 控制器训练

训练了 5 成员的轻量线性集成（CPU，Q 回归 + 同前缀排序），没有微调基础 LLM。13 个训练状态、7 个验证/校准状态。保守策略在 7 个校准状态中全部选择 STOP。

验证诊断：Q RMSE 0.3812，采样 oracle regret 0.2070，经验区间覆盖率 1.0。**这些值来自同一校准集和低重复数的噪声标签，不能当作独立测试性能或校准保证。** 单一剩余预算也无法证明预算感知收益。

## 实测后修复的代码

1. 显式要求 Jinja2>=3.1；兼容镜像旧 pip 的安装步骤，避免 editable 构建问题。部署时使用唯一命名修复包并核对实际文件，避免 Cloud Shell 上传重名后误用旧脚本。
2. 自动精度只在所选 GPU **原生**支持 BF16 时选择该类型。PyTorch 的默认检查包含仿真支持，导致本次 T4 被自动选为 bfloat16。后续 T4 自动选择 FP16；本次原始数据保持 bfloat16 标记，**没有重跑或声称已测得加速**。参见 [PyTorch 2.9.1 实现](https://github.com/pytorch/pytorch/blob/v2.9.1/torch/cuda/__init__.py#L171)。
3. 修复 Linux/macOS 的 log1p 最末位差异导致的导入失败：特征验证使用 1e-12 容差，仍拒绝明显改动、NaN、布尔值和不符合长度的特征，状态 ID 与题目分组仍精确核对。保留原始特征用于训练。

最终 **30 项离线测试通过**，真实数据在本地重新训练验证通过。后两项属于试跑完成后的代码修复，不能追溯当作本轮实验的运行配置。

## 费用与资源

按本次所有已知机器运行时段和磁盘/网络用量保守估计，累计试跑费用 **低于 2 美元**，这是规划估计，不是已结算账单。查看实际及 Live costs 页面时均显示 No data found；不能把界面的零当作零费用。

最终实例列表：`voc-pilot-001`、`voc-pilot-search-001` 均为 TERMINATED；Router 列表为空；本地临时结果导出服务也已关闭。两个 100GB 启动盘保留，后续仍有少量存储费。没有运行中的 GPU、预约、长期承诺或修改学校的公网 IP 禁止策略。

## 下一步

先修复最终答案阶段：约束为短 boxed 数字，并在小样本上检查有效答案率；同时检查安全算式解析/前缀长度如何提高 VERIFY 覆盖。不要直接扩大当前格式错误占多数的数据。沿用 Qwen3-0.6B 和单张 T4 即可验证这些问题；精度改为 FP16 后需重新采样，不能把不同协议/精度的结果直接合并。

确认答案格式和 VERIFY 覆盖后，再采集多 checkpoint、多预算训练集，并在未见过的 GSM8K test / MATH-500 上比较正式 baselines。更大模型是否有必要，应由下一轮有效答案率与价值标签质量决定。本次没有启动额外 GPU 实验，也没有花费新的训练预算。

## 复现与文件

本次推理源码指纹 `162005eef2a999abbfe6568605e23cbf60601d15ce226c03ee482f59dca19805` 已核对与 commit `3c0c6ae` 的两个 Python package 完全一致；试跑部署/配置保存在 `78543f2`。后续修复见当前分支代码。

无需 GPU，可重训控制器：

```bash
python -m voc_controller train \
  --input artifacts/smoke20-20261108/collection \
  --output outputs/smoke20-reproduced-001
python3 -m unittest discover -s tests -q
```

- `collection/`：完整 manifest、20 状态、120 rollout、空错误文件。
- `controller/`：云端原始 model.json、targets.json、training_report.json。
- `verified_summary.json`：本地完整性核验与指标。
- `sha256.json`：归档文件哈希。
- 本地全量云端归档：`outputs/gcp-results-20261108/outputs/`，包含原配置中断记录和环境失败记录；未将这些记录混入完成的实验。
