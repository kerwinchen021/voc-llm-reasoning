# Evaluation

[Results by cohort](../results/README.md) · [Scoring contract](zhuowei/README.md) · [Analysis notebook](replication.ipynb) · [Saved responses and replay](zhuowei/paper_baselines/REPRODUCE.md)

## Choose a starting point

1. **Check the final table without dependencies.** Run `python3.11 scripts/summarize_replication.py` from the repository root. It verifies coverage of the 738 graded rows and reports paired STOP outcomes.
2. **Recompute the confidence intervals.** Open [replication.ipynb](replication.ipynb) in a Python 3.11 Jupyter kernel with NumPy. Run all cells from this directory or the repository root. The notebook reads the CSV, averages the two seeds for each question, calls the original 20,000-draw analysis and checks the resulting estimates and intervals against the saved JSON.
3. **Grade model outputs against gold answers.** Follow the [replay guide](zhuowei/paper_baselines/REPRODUCE.md). It explains how to restore the original JSONL outputs and pin the dataset revision. The CSV and notebook can be read before extraction.
4. **Run inference.** Start with the [three-question walkthrough](../docs/DEMO.md). Use an independent directory for new results.

## Study design

The [initial protocol](zhuowei/PROTOCOL.md) records the original 50-question selection and pre-integration plan. The [executed study](../results/v68-math500-20261203/README.md) used balanced versus early exit disabled as its primary contrast. The team subsequently tested a development-selected fixed cap and a development-calibrated random policy on separate cohorts. See the [replication design](../results/v68-random-stop-replication/PROTOCOL.md) for the primary comparison and budget rule.

All formal MATH-500 comparisons use two matched inference seeds. Preserve question ordering and keep the two seeds together in paired resampling. In particular, the 246 attempts per policy in the replication represent 123 independent question units. The [older four-action experiments](zhuowei/archive/README.md) and the [development tasks](../controller/v68/results/dev_qwen3_0.6b_table.md) are reported separately.
