# Value of Computation

**Counterfactual Action-Value Learning for Efficient LLM Reasoning**

COMSE6998-007 | Fall 2026 | Course project

Private repository: [kerwinchen021/voc-llm-reasoning](https://github.com/kerwinchen021/voc-llm-reasoning).

| Team member | UNI |
| --- | --- |
| Wenhe Ma | wm2544 |
| Panfeng Jiang | pj2479 |
| Zhuowei Chen | zc2858 |

## Status

The first **fixed-budget CoT baseline** now has executable Python code:
two-stage Qwen3 generation, GSM8K/MATH-500 loading, answer grading, raw
cost accounting, per-problem logs, and run summaries.

Offline harness checks pass. **Real-model inference and benchmark results
have not been validated in this environment**: PyTorch, Transformers,
datasets, and weights are not installed. MATH-500's optional Math-Verify
integration is also untested here. No performance improvement is claimed.

The latest review fixed numeric grading for signed fractions (including a
negative denominator) and added regression checks. This does not substitute
for a real-model smoke run and validation of the optional MATH grader.

Confidence early stopping, metacognitive control, counterfactual rollout
generation, learned value prediction, calibration, and oracle regret remain
planned work. See [the Chinese baseline guide](docs/BASELINE_ZH.md).

## Run the first baseline

Use Python 3.10+ (3.11 was used for the offline tests). From the project root:

```bash
# Offline plumbing check; uses scripted outputs, no model and no downloads.
python3.11 -m voc_baseline --config configs/fixture.json --output outputs/fixture-001
python3.11 -m unittest discover -s tests -v

# Real inference setup; downloads dependencies, then model/data on first run.
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[hf]'

# Check one original training problem at three reasoning budgets first.
python -m voc_baseline --config configs/gsm8k_smoke.json --limit 1 --output outputs/gsm8k-one-001

# Then the suggested 20-problem development run (60 attempts, one seed).
python -m voc_baseline --config configs/gsm8k_smoke.json --output outputs/gsm8k-dev-001
```

The example backbone, `Qwen/Qwen3-0.6B`, is a small engineering starting
point, **not a proposal requirement or a selected final research model**.
The adapter supports dense Qwen3 thinking checkpoints; other model families
need a prompt/stopping adapter. Use one identical checkpoint for comparisons.
Do not tune on held-out GSM8K test or MATH-500.

Each run writes `manifest.json`, `records.jsonl`, `summary.json`, and
`summary.csv`. Existing nonempty output directories are refused. The fixture
is visibly marked `fixture_only`; its character counts and scripted scores
are not model tokens or benchmark results.

The baseline caps reasoning at B generated tokens, allows natural early
completion, and then grants up to A final-answer tokens. It continues exact
token IDs, inserting a closing thinking marker when needed. Both generation
phases count toward generated-token cost; both input lengths and synchronized
inference times are recorded separately. This implementation re-prefills the
prefix on the second call; use consistent accounting for future controllers.
No unlike cost units are added and no scalar lambda is chosen yet.

## Research question

Can action-specific counterfactual value estimates improve the choice of
what computation to perform next, improving the reasoning accuracy–cost
tradeoff after accounting for the controller's own overhead?

Freeze one open-weight reasoning LLM. Save partial reasoning states at
selected checkpoints, and fork controlled continuations from each identical
prefix:

| Action | Planned behavior |
| --- | --- |
| STOP | End reasoning and finalize an answer. |
| CONTINUE | Resume the saved reasoning state for a fixed token allowance. |
| VERIFY | Check an eligible intermediate step with Python/SymPy; available only when a meaningful executable check exists. |
| RESTART | Try an alternative strategy. |

Repeated rollouts with ground-truth outcomes provide estimates of:

```text
Q(s, a) ≈ E[1{predicted_answer = ground_truth} − λ C | s, do(a)]
```

The cost C includes generated tokens, tool calls, and controller overhead.
The cost convention and its units must be defined before comparison;
different resource units must not be added without a declared normalization.

Train a lightweight, uncertainty-calibrated controller using causal state
features and remaining budget, with paired action outcomes supplying
offline labels. Combine value regression with within-prefix action ranking.
Ground-truth answers and future outcomes are not inference-time inputs.

## Planned baselines

1. Fixed-budget chain-of-thought — code present, real-model validation pending.
2. Confidence-based early stopping — planned.
3. Budget-matched metacognitive control — planned.

The third baseline's implementation remains to be selected and documented.
CoT2-Meta is a related-work reference in the proposal, not a claim that a
full reproduction is already available. Any simplified implementation must
be explicitly labeled. s1 is not substituted for these three comparisons.

## Planned evaluation

Evaluate on held-out GSM8K and MATH-500 problems, reporting:

- Answer accuracy versus total measured inference cost, including tool use,
  restarts, final answers, and controller overhead.
- Action-value calibration.
- Regret relative to an offline rollout-based oracle.
- Ablations for verification, counterfactual training, and budget awareness.

Use the same frozen backbone and consistent scoring rules across methods.
Tune thresholds and other choices using training/validation data, not the
final held-out evaluation set. Split by original problem, not by prefix.

## Layout

```text
voc_baseline/ Executable fixed-budget baseline and shared experiment code
tests/        Offline grading, failure-accounting and experiment checks
examples/     Toy fixtures, explicitly not benchmark data
baselines/    Status of the three proposal comparison methods
controller/   Action-value learning and action selection
inference/    Frozen-model access, checkpoints, and action execution
rollouts/     Repeated, paired continuations from identical prefixes
evaluation/   Correctness, total cost, calibration, regret, and ablations
configs/      JSON run settings and reproducibility conventions
results/      Reviewed experimental summaries (none yet)
docs/         Proposal checklist and suggested team plan
scripts/      Local GitHub publishing helper
```

## First milestone

Validate the implemented shared inference/evaluation code against one real
model problem and then a small training-data run. A proposed development
smoke test uses 20 GSM8K
training examples, reasoning budgets of 512 / 1,024 / 2,048 tokens, and the
same final-answer allowance (for example, 128 tokens) for all runs.

Those numbers and any model selection are **engineering suggestions**, not
requirements stated by the proposal or final experiment settings.
STOP/CONTINUE can be implemented first; VERIFY/RESTART remain planned
project actions rather than optional replacements for the proposal.

See [the proposal checklist](docs/PROPOSAL_ALIGNMENT.md),
[the development plan](docs/PLAN.md), and
[local publishing instructions](docs/PUBLISH.md).

## 三人分工（建议）

按“模型与数据 → 实验运行与 Controller → 评分与对照实验”划分主责。
下面是根据当前代码提出的安排，不是 proposal 中已经约定的分工；可以
按个人优势互换。每个人都负责自己模块的代码、测试、实验和报告内容。

| 成员 | 当前 baseline 阶段 | 后续完整项目主责 |
| --- | --- | --- |
| **Wenhe Ma（wm2544）** | 负责 `voc_baseline/inference.py`、`data.py` 的模型与数据接入；配置推理环境，确认模型/tokenizer revision、数据划分和采样设置；跑通单题真实推理，检查两阶段 token 上限和原始前缀续写。 | 维护冻结模型与推理后端，实现保存/恢复 checkpoint，以及 STOP、CONTINUE、VERIFY、RESTART 的执行接口；提供 token、工具调用和耗时测量。 |
| **Panfeng Jiang（pj2479）** | 负责 `voc_baseline/runner.py`、`config.py`、`cli.py`；完善批量实验、seed 管理、日志与成本记录；组织 20 题 × 3 档预算的开发实验，保证不同预算使用同一组题目且失败记录完整保留。 | 实现 identical-prefix 的重复配对 rollouts、成本敏感的动作价值标签、value regression + within-prefix ranking、轻量 VoC Controller 与不确定性校准。 |
| **Zhuowei Chen（zc2858）** | 负责 `voc_baseline/grading.py`、`evaluation/` 和评分相关测试；验证 GSM8K 数值评分、MATH-500 的 Math-Verify 集成及无效答案处理；抽查输出，核对准确率、成本汇总与失败样本分母。 | 实现 confidence-based early stopping 和 budget-matched metacognitive-control 两类对照；负责准确率–成本曲线、action-value calibration、oracle regret、三项消融及结果分析。 |

### 第一阶段各自交付什么

1. **Wenhe：真实推理接通。** 交付环境/依赖记录、固定的模型与数据
   revision，以及一个真实训练题的推理文本、最终答案和 token/耗时日志。
2. **Panfeng：批量实验可复现。** 交付三档预算的运行配置和完整
   `manifest.json`、`records.jsonl`、`summary.json`、`summary.csv`；从
   新输出目录能够重跑。先完成离线流程，再接 Wenhe 的真实后端。
3. **Zhuowei：评分与统计可信。** 交付正确/错误/无效答案的评分检查，
   核对三档预算的汇总表；公开测试集加载和评分适配可用自编样例检查，
   阈值、格式和预算选择只在训练/验证数据上确定。

20 题和三档预算仍是开发建议。第一阶段验收目标是“真实模型的 baseline
跑通且统计可信”，不要求提前证明 Controller 有收益。

### 三个人需要先统一的接口

- **模型与数据：** 固定同一模型/tokenizer、prompt、原题 ID、训练/验证
  划分与采样设置。最终 GSM8K test 和 MATH-500 留到配置冻结后评估。
- **推理与运行：** 当前沿用 `Problem`、`Generation` 和逐题记录结构；
  后续 checkpoint 至少保存原题 ID、准确 token 前缀、模型 revision、
  采样 seed、已用/剩余预算与动作可用性。变更接口前一起确认。
- **成本与标签：** Wenhe 提供底层测量，Panfeng 记录并构造训练标签，
  Zhuowei 核对汇总和比较口径。token、工具、延迟与 Controller 开销先
  分别记录，统一归一化方式后再定义 λ；标准答案不进入在线策略输入。
- **集成与报告：** 每人测试自己的模块，由另一位交叉检查。三人共同
  验收一条端到端流程、复现实验和审阅结论；各自撰写所负责模块的报告
  章节，再共同完成方法、结果与局限的整体说明。

## Related work named in the proposal

- *Knowing When to Quit: A Principled Framework for Dynamic Abstention in LLM Reasoning.*
- *CoT2-Meta: Budgeted Metacognitive Control for Test-Time Reasoning.*

These titles identify the proposal's related work; inclusion here does not
assert code availability or completed reproduction. Record original sources,
licenses, and modifications before incorporating any external code.

## Collaboration

Work on task branches and review changes before merging. Do not commit
credentials, raw datasets, model weights, private logs, or unreviewed outputs.
