# Value of Computation

**Counterfactual Action-Value Learning for Efficient LLM Reasoning**

COMSE6998-007 | Fall 2026 | Course project

Private repository: [kerwinchen021/voc-llm-reasoning](https://github.com/kerwinchen021/voc-llm-reasoning).

## 项目目标

训练一个轻量的 VoC Controller，让同一个冻结 LLM 根据当前推理状态和剩余预算，
选择 STOP、CONTINUE、VERIFY 或 RESTART，研究能否改善准确率与计算成本的平衡。

对照方法按 proposal 保留三类：Fixed-budget CoT、Confidence-based early stopping、
Budget-matched metacognitive control。

## 当前进度

第一版 Fixed-budget CoT 代码已完成，支持两阶段生成、评分和成本日志。
离线测试已通过，真实模型实验还需要跑通；另外两类 baseline 和 Controller 待实现。

## 快速开始

使用 Python 3.10+，建议 3.11。在项目根目录运行：

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[hf]'
python -m voc_baseline --config configs/gsm8k_smoke.json --output outputs/gsm8k-dev-001
```

首次运行会下载模型和数据。想先检查一道题，可以在最后一条命令中加上 `--limit 1`。

默认使用 Qwen3-0.6B，在 20 道 GSM8K 训练题上比较 512 / 1024 / 2048 的推理预算，
每次最多再生成 128 个答案 token。这些只是起步配置，后面可以按算力和验证结果调整。

结果在 `outputs/gsm8k-dev-001/`：`summary.csv` 看汇总，
`records.jsonl` 看每题输出。再次运行换一个输出目录即可。
更多命令见[运行说明](docs/BASELINE_ZH.md)。

## 三人分工（建议）

| 成员 | 主责 | 主要工作 |
| --- | --- | --- |
| Wenhe Ma（wm2544） | 模型、数据和推理 | 跑通模型与固定预算 baseline，后续支持 checkpoint 和四种动作的执行。 |
| Panfeng Jiang（pj2479） | Rollout 和 Controller | 从同一前缀采样不同动作，构造动作价值标签，训练轻量 Controller。 |
| Zhuowei Chen（zc2858） | 对照实验和评估 | 实现另外两类 baseline，检查评分，整理准确率–成本曲线和消融结果。 |

每个人负责自己模块的代码和实验；三人一起完成集成、结果分析、报告和 presentation。
分工可以按个人优势互换。

## 开发顺序

1. **先跑通 baseline：** 用少量 GSM8K 训练题得到第一张准确率–成本结果表。
2. **再做 Controller：** 先实现 STOP / CONTINUE 的配对采样和动作价值学习，完成一次端到端比较。
3. **最后补齐实验：** 加入 VERIFY / RESTART 和另外两类 baseline，在 GSM8K、MATH-500 上评估并完成报告。

按这个顺序逐步实现。Proposal 中的 calibration、oracle regret 和三项消融仍保留在
[对齐表](docs/PROPOSAL_ALIGNMENT.md)中；有实现简化就在报告里说明。
更具体的阶段安排见[开发计划](docs/PLAN.md)。

## 实验约定

- 比较时使用同一个冻结模型、相同的题目和一致的评分规则。
- 成本包括推理和最终答案；加入工具、重启和 Controller 后也计入相应开销。
- 在训练/验证数据上调整设置，最后再评估测试集；失败或无效答案也保留在统计中。
