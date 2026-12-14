# v68 controller

[Run a worked example](../docs/DEMO.md) · [Model configuration](v68/model/voc_v68_controller.json) · [Development results](v68/results/dev_qwen3_0.6b_table.md) · [Training guide](v68/README.md)

The deployed policy decides whether to stop at each answer token. With the [demo environment](../docs/DEMO.md) active, run a single question from the repository root.

```bash
python controller/v68/scripts/voc_controller.py --model Qwen/Qwen3-0.6B \
  --weights controller/v68/model --mode balanced --device cpu \
  --question 'A store sells 3 pens for $2. How much do 12 pens cost?'
```

The command returns JSON. Inspect `answer`, `action`, `stop_at`, `generated_tokens`, `controller_seconds` and `seconds`. The expected arithmetic answer is 8. The model can make mistakes. A fresh run can vary by device and precision.

## Decision rule

The frozen model samples up to 64 thinking tokens, then generates its answer greedily. At each step the controller reads two projected hidden states, the current position, the length of the thinking stage and rolling statistics of log probability and entropy. A fitted policy combines the standardized features with a rolling stop probability. When the decision score is positive the runner asks for a final answer. The [online implementation](v68/scripts/voc_controller.py) includes prompt construction and token accounting.

| Mode | Cost weight | MMLU-Pro + TabMWP accuracy | Mean generated tokens |
|---|---:|---:|---:|
| `accuracy_first` | 0.05 | 43.11% | 318 |
| `balanced` | 0.20 | 42.89% | 286 |
| `token_first` | 0.40 | 40.82% | 232 |

These are out-of-fold development results across 4,400 question and seed pairs. See [the transfer experiment](../results/v68-math500-20261203/holdout/RESULTS.md) for performance on MATH-500. The [training pipeline](../rollouts/README.md) requires CUDA for trajectory and exit collection. The demo uses the exported weights and runs on CPU, CUDA or Apple MPS.

The [development trajectories](https://github.com/kerwinchen021/voc-llm-reasoning/blob/3a27eb4e45b75e0211af7fd7fe5bd2ecda593353/data/rows.jsonl) are only needed to repeat training. The commit that holds them is part of `main`'s history, so any full (non-shallow) clone can export them. Run the following from the repository root.

```bash
git show 3a27eb4e45b75e0211af7fd7fe5bd2ecda593353:data/rows.jsonl > controller/v68/data/rows.jsonl
git hash-object controller/v68/data/rows.jsonl
```

The expected Git blob is `1bcdf23f8e02b5f94744b01be7f63962da459b71`. The [proposal and scope notes](../docs/PROPOSAL_ALIGNMENT.md) cover earlier action sets and the separate verification study.
