# Results

| File | What it is |
|---|---|
| `dev_qwen3_0.6b.json` | Out-of-fold summary written by `scripts/train_eval.py` on the Qwen3-0.6B development set (MMLU-Pro 477 + TabMWP 623 questions × 4 seeds = 4,400 runs). One entry per configuration: accuracy (`acc`, %), average generated tokens (`tok`), the reference's accuracy and tokens on the same runs (`o70_acc`, `o70_tok`), the difference (`delta`, points), token saving (`saving`, %) and the number of dataset × seed cells won (`cells` / `ncells`). |
| `dev_qwen3_0.6b_table.md` | The same numbers as a Markdown table (`make table`). |

All numbers are out-of-fold: questions are split in two halves by `sha256("v68-fold/" + question id)`; every configuration is fitted on one half and scored on the other, in both directions. The plot `figures/dev_tradeoff.png` is drawn from `dev_qwen3_0.6b.json` by `make figure`; `notebooks/dev_results_analysis.ipynb` walks through the same file.

Your own runs (`make reproduce RES_DIR=... OUT=results/my_run.json`) are written here too; `results/*.json` and `results/*.md` are tracked by git, so commit them only when you mean to.
