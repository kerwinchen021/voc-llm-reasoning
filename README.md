# Value of Computation for Efficient LLM Reasoning

**COMS E6998-007 · Columbia University · Fall 2026**  
Wenhe Ma · Panfeng Jiang · Zhuowei Chen

[Run the demo](docs/DEMO.md) · [Results and failure cases](results/README.md) · [Analysis notebook](evaluation/replication.ipynb) · [Reproduce experiments](evaluation/zhuowei/paper_baselines/REPRODUCE.md) · [中文](#中文)

**When should a reasoning model stop?** We trained a lightweight controller to decide after each answer token whether frozen Qwen3-0.6B should continue reasoning or return a final answer. We measured how much computation the policy saves, what it costs in accuracy, and whether the model's internal state helps it choose better stopping points than a random schedule with a similar token budget.

## What we found

On **123 MATH-500 questions held out for replication**, the token-first policy used **15.26% fewer generated tokens** and saved **1.51 seconds** per attempt relative to the same pipeline with early exit disabled. Accuracy fell by **4.07 percentage points**. At a similar token cost, the learned policy got one more answer right than random stopping across 246 paired attempts.

| Policy | Correct | Accuracy | Tokens per attempt | Seconds per attempt |
|:--|--:|--:|--:|--:|
| Early exit disabled | 112 / 246 | 45.53% | 464.53 | 12.038 |
| **v68 token-first** | **102 / 246** | **41.46%** | **393.64** | **10.533** |
| Random stopping | 101 / 246 | 41.06% | 400.80 | 10.246 |

Each question used the same two seeds across all three policies. Times include controller overhead on Apple M5, MPS FP16. The learned policy's accuracy difference from random stopping was **+0.41 pp** (paired 95% interval **−3.66 to +4.47**). This interval includes zero, so the evidence leaves a learned advantage uncertain.

[Replication report](results/v68-random-stop-replication/test/RESULTS.md) · [738 graded attempts](results/v68-random-stop-replication/test/report/per_attempt.csv) · [All four test cohorts](results/README.md) · [17 configurations on the original 50 questions](results/v68-remaining-baselines/RESULTS.md)

## Try it

### Verify the table offline

From the repository root, run the following command with Python 3.11. It uses only the standard library and the committed CSV.

```bash
python3.11 scripts/summarize_replication.py
```

The script checks the question, seed and method pairs, prints the three rows above and shows where stopping changed correctness. To recompute the paired intervals, open the [executed notebook](evaluation/replication.ipynb). Both paths use the recorded predictions.

### Run the model

Follow the [step-by-step tutorial](docs/DEMO.md) for installation, a one-question CPU test, a three-question comparison, expected outputs and troubleshooting. The first run downloads the Qwen checkpoint and dataset. The controller weights are included. No paid API is required. The [full replay guide](evaluation/zhuowei/paper_baselines/REPRODUCE.md) covers the original evaluation environment, archived model responses and re-scoring.

## How the controller works

![v68 decisions from reasoning traces through controller training to online stopping](controller/v68/figures/voc_pipeline_figure1.png)

1. **Collect outcomes.** At successive prefixes of a reasoning trace, request a final answer. Compare its correctness and token cost with continuing from that point.
2. **Learn the stopping rule.** The controller uses projected hidden states, position, recent log probabilities and entropy. A cost weight sets the preference for accuracy or shorter answers.
3. **Evaluate transfer.** Freeze the weights learned on MMLU-Pro and TabMWP. Apply the controller to MATH-500 with a shared prompt, thinking prefix and answer procedure for the matched comparisons.

The [development table](controller/v68/results/dev_qwen3_0.6b_table.md) reports four seeds over 1,100 MMLU-Pro and TabMWP questions. The [MATH-500 results](results/README.md) cover 373 distinct formal test questions. The two evaluations use different tasks and baselines. The [scope notes](docs/PROPOSAL_ALIGNMENT.md) distinguish the deployed STOP/CONTINUE policy from earlier four-action work.

## Repository guide

| Area | Where to look | Contributor |
|---|---|---|
| Inference and integration | [Question preparation and runner](inference/), [fixed-budget harness](voc_baseline/), [integration tests](tests/test_e2e.py) | Wenhe Ma |
| Controller | [Training and deployment](controller/), [parameters](controller/v68/model/), [development results](controller/v68/results/) | Panfeng Jiang |
| Baselines and evaluation | [Methods](baselines/), [scoring and protocols](evaluation/), [analysis](results/) | Zhuowei Chen |

## 中文

本项目研究大模型在什么时候应该停止推理。最终的 v68 控制器逐个 token 决定继续生成或提前作答。在 123 道独立复验题上，提前停止平均节省 15.26% 的生成 token 和 1.51 秒，准确率下降 4.07 个百分点。相似成本下，学习式早停比随机早停多答对 1 次，差异的 95% 置信区间包含零。

[运行教程](docs/DEMO.md) · [控制器说明](controller/v68/README.md) · [评测与失败案例](results/README.md) · [复现步骤](evaluation/zhuowei/paper_baselines/REPRODUCE.md)
