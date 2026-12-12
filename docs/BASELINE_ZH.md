# 第一版 baseline：设计与运行

> 这份文档记录早期固定预算框架。最终 v68 版本请使用[演示教程](DEMO.md)和[复现实验指南](../evaluation/zhuowei/paper_baselines/REPRODUCE.md)。

当前实现的是 proposal 中的 **Fixed-budget CoT**。它适合作为第一条
baseline：先测出固定推理预算下的准确率与成本，之后才能判断 Controller
是否用同样或更少的资源得到更好的结果。它还不能代替另外两类 baseline。

## 实验约定

1. 使用同一份冻结的 dense Qwen3 模型与 tokenizer。示例选用
   `Qwen/Qwen3-0.6B` 方便开始接线，并未确定正式研究模型。
2. 每题先最多生成 B 个推理 token；自然结束可以提前停止，不强迫凑满。
3. 从原始 token 前缀继续生成最终答案，统一最多 A 个 token。预算耗尽时
   插入 `</think>`，不会把截断的推理直接当最终答案。
4. B 的示例值为 512、1024、2048，A 为 128。它们都是开发建议，正式
   设置应在训练/验证数据上确定。小模型、小预算的结果不代表最终上限。
5. 同一组题目、prompt、采样设置与随机种子用于各预算。标准答案只进入
   评分器，不进入模型 prompt 或动作输入。
6. 推理与答案两阶段的生成 token 都计费；插入的提示 token、第二次调用
   对原前缀的重新处理通过输入长度和耗时体现。不同成本单位保持分开。

这个阶段不实现 VERIFY/RESTART，也没有删掉它们的研究范围；它们应在
Controller 和完整对照阶段实现。固定预算 baseline 本身没有工具调用或
Controller，因此对应开销是零。

## 离线检查

在项目根目录运行，无需安装模型依赖：

```bash
python3.11 -m unittest discover -s tests -v
python3.11 -m voc_baseline --config configs/fixture.json --output outputs/fixture-001
```

模拟器使用三道自编题，分别产生正确、错误和无效答案，用来检查分母与
日志。它的 token 单位是字符，输出会标注 `fixture_only`，不能写入实验
结果表。再次运行需要换一个输出目录，已有日志不会被覆盖。

## 真实模型运行

需要 Python 3.10+，建议先用 3.11 创建独立环境。下面的安装和首次运行会
联网下载依赖、公开数据及模型权重：

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[hf]'
python -m voc_baseline --config configs/gsm8k_smoke.json --limit 1 --output outputs/gsm8k-one-001
python -m voc_baseline --config configs/gsm8k_smoke.json --output outputs/gsm8k-dev-001
```

默认自动选择 CUDA、Apple MPS 或 CPU。CPU 适合接线检查，完整跑题的速度
需要实际测量。代码只支持 dense Qwen3 的 thinking 格式，更换其他系列
需要显式适配，不能只改模型名称。

正式 MATH-500 入口已经提供，但应在开发完成、评估规则固定后运行：

```bash
python -m pip install -e '.[hf,math]'
python -m voc_baseline --config configs/math500_eval.json --output outputs/math500-eval-001
```

GSM8K 正式测试可复制 smoke 配置，将 `purpose` 改成 `evaluation`，
`data.split` 改成 `test`，`data.partition` 改成 `all`，`data.limit` 改成
`null`。训练集按原题内容划分 train/validation，不能按推理前缀划分。
MATH-500 只作为 held-out test 使用。

## 输出与检查

- `manifest.json`：有效配置、模型/数据 revision、样本 ID、环境版本、
  prompt、成本约定和代码摘要。
- `records.jsonl`：每个题目/预算/seed 的两阶段文本、准确 token ID、
  分数、错误以及成本。无效和失败记录不会从分母移除。
- `summary.json` / `summary.csv`：按预算汇总准确率和各项成本。成本均值
  同时给出完整测量样本数量；失败调用消耗的未知计算量不会伪装成零。

`score_ready_for_reporting` 仅表示运行完整且没有运行/评分错误；它不代表
结果已经通过研究审查。第一轮运行还包含冷启动影响。多 seed 的聚合
准确率不是置信区间，后续需以原题为抽样单位估计不确定性。

当前已通过离线测试。此环境没有推理依赖和模型权重，真实 Qwen3 生成、
公开数据加载及 MATH-500 的 Math-Verify 集成尚未实测。因此不能声称
已经跑通真实 baseline，更不能声称优于任何方法。

## 后续顺序

先完成单题真实运行与输出抽查，再做小规模 GSM8K 开发实验；确认评分
和成本统计后，增加 confidence early stopping。元认知控制对照应明确
可用动作与总预算；简化版本要标明简化范围。最后才开展反事实 paired
rollouts、VoC Controller、calibration、oracle regret 与三项消融。

## 实现依据

- [Qwen 官方两阶段 thinking-budget 示例](https://github.com/QwenLM/Qwen3/blob/main/docs/source/getting_started/thinking_budget.md)
- [Qwen3 模型卡与采样建议](https://huggingface.co/Qwen/Qwen3-0.6B)
- [Transformers 4.57.1 generation 接口](https://huggingface.co/docs/transformers/v4.57.1/en/main_classes/text_generation)
- [GSM8K 数据卡](https://huggingface.co/datasets/openai/gsm8k)
- [MATH-500 数据卡](https://huggingface.co/datasets/HuggingFaceH4/MATH-500)
- [Math-Verify](https://github.com/huggingface/Math-Verify)
