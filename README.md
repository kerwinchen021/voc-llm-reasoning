# The Price of Thought: Learning When LLMs Should Stop Reasoning

**COMS E6998-007 · Columbia University · Fall 2026**  
Wenhe Ma · Panfeng Jiang · Zhuowei Chen

[Run the demo](docs/DEMO.md) · [Paper tables and code](docs/PAPER_RESULTS.md) · [Results and failure cases](results/README.md) · [Analysis notebook](evaluation/replication.ipynb) · [Replay the MATH-500 studies](evaluation/zhuowei/paper_baselines/REPRODUCE.md)

**When is another token worth its cost?** Our Value of Computation (VoC) controller reads the frozen model's hidden states and decides at each answer token whether to stop or continue. It uses 271 learned parameters per operating mode. We also estimate how much accuracy a larger token budget normally buys on each task, so we can compare methods that spend different amounts of compute.

## What we found

### Development results

We evaluated Qwen3-0.6B on 477 MMLU-Pro and 623 TabMWP questions with four seeds each. All four attempts for a question stayed in the same fold. The [development results](controller/v68/results/dev_qwen3_0.6b_table.md) separate the effect of shortening the thinking stage from the effect of stopping the answer early.

| Method | Accuracy | Mean generated tokens |
|:--|--:|--:|
| Original70 reference controller | 39.25% | 725 |
| Short thinking, full answer | 43.32% | 334 |
| VoC accuracy-first | 43.11% | 318 |
| **VoC balanced** | **42.89%** | **286** |
| VoC token-first | 40.82% | 232 |

Balanced VoC saved **14.34%** of generated tokens at a cost of **0.43 percentage points** of accuracy compared with the same short-thinking pipeline with early exit disabled. The larger **60.6%** saving against Original70 includes the change in generation protocol. Both comparisons use unrounded means.

**Why two actions?** Adding VERIFY and RESTART to the accuracy-first policy raised accuracy from 43.11% to 44.36% and increased mean cost from 318 to 389 tokens. The additional accuracy was in line with what the extra budget could buy. We kept STOP and CONTINUE for online inference. [Five four-action variants and archived code](docs/PAPER_RESULTS.md#four-action-experiments)

### Full benchmarks in the paper

The development-trained policy ranked first by **combined budget-adjusted score** in Table 4. It scored +5.09 on MATH-500 and +0.56 on GSM8K, for a sum of **+5.65**. Each score measures accuracy above a simple budgeting strategy at the same token cost. Methods that used more tokens reached higher raw accuracy. [Benchmark sizes, scoring and available evidence](docs/PAPER_RESULTS.md#full-benchmarks)

### Independent MATH-500 replication

On **123 MATH-500 questions held out for replication**, the token-first policy used **15.26% fewer generated tokens** and saved **1.51 seconds** per attempt relative to the same pipeline with early exit disabled. Accuracy fell by **4.07 percentage points**. At a similar token cost, the learned policy got one more answer right than random stopping across 246 paired attempts.

| Policy | Correct | Accuracy | Tokens per attempt | Seconds per attempt |
|:--|--:|--:|--:|--:|
| Early exit disabled | 112 / 246 | 45.53% | 464.53 | 12.038 |
| **v68 token-first** | **102 / 246** | **41.46%** | **393.64** | **10.533** |
| Random stopping | 101 / 246 | 41.06% | 400.80 | 10.246 |

Each question used the same two seeds across all three policies. Times include controller overhead on Apple M5, MPS FP16. The learned policy's accuracy difference from random stopping was **+0.41 pp** (paired 95% interval **−3.66 to +4.47**). This interval includes zero, so the evidence leaves a learned advantage uncertain.

[Replication report](results/v68-random-stop-replication/test/RESULTS.md) · [738 graded attempts](results/v68-random-stop-replication/test/report/per_attempt.csv) · [All four test cohorts](results/README.md) · [17 configurations on the original 50 questions](results/v68-remaining-baselines/RESULTS.md)

## Try it

### Check the recorded results offline

Run both commands from the repository root with Python 3.11. They use only the standard library.

```bash
python3.11 controller/v68/scripts/make_table.py controller/v68/results/dev_qwen3_0.6b.json
python3.11 scripts/summarize_replication.py
```

The first command prints the development table from saved summaries. The second checks question, seed and method pairs in the replication CSV and reports which answers changed. The [executed notebook](evaluation/replication.ipynb) recomputes paired intervals.

### Run the model

Follow the [step-by-step tutorial](docs/DEMO.md) for installation, a one-question CPU test, a three-question comparison, expected outputs and troubleshooting. The first run downloads the Qwen checkpoint and dataset. The controller weights are included. No paid API is required. The [full replay guide](evaluation/zhuowei/paper_baselines/REPRODUCE.md) covers the original evaluation environment, archived model responses and re-scoring.

## How the controller works

![Research design for the four candidate actions and offline training](controller/v68/figures/voc_pipeline_figure1.png)

*The diagram includes the four actions tested during development. The [online runner](inference/run_math500.py) uses the two-action policy.*

1. **Collect outcomes.** At successive prefixes of a reasoning trace, request a final answer. Compare its correctness and token cost with continuing from that point.
2. **Learn the stopping rule.** The controller uses projected hidden states, position, recent log probabilities and entropy. A cost weight sets the preference for accuracy or shorter answers.
3. **Evaluate transfer.** Freeze the weights learned on MMLU-Pro and TabMWP. Apply the controller to MATH-500 with a shared prompt, thinking prefix and answer procedure for the matched comparisons.

The [paper guide](docs/PAPER_RESULTS.md) maps experiments to source files and explains the evaluation protocols. The [scope notes](docs/PROPOSAL_ALIGNMENT.md) trace the changes from the proposal to deployment.

## Repository guide

| Area | Where to look | Contributor |
|---|---|---|
| Inference and integration | [Question preparation and runner](inference/), [fixed-budget harness](voc_baseline/), [integration tests](tests/test_e2e.py) | Wenhe Ma |
| Controller | [Training and deployment](controller/), [parameters](controller/v68/model/), [development results](controller/v68/results/) | Panfeng Jiang |
| Baselines and evaluation | [Methods](baselines/), [scoring and protocols](evaluation/), [analysis](results/) | Zhuowei Chen |

`main` is the only branch and the submitted version of the project. Panfeng Jiang's former `Panfeng-Final` branch is merged into it: its controller code, tests and notebook live under [controller/v68](controller/v68/). Its full research history (experiment logs, intermediate runs and paper drafts, about 4 GB) stays in main's commit history and under the tag `archive/Panfeng-Final-full`, outside the working tree. Earlier personal branches are kept the same way as `archive/…` tags.
