# MATH-500 evaluation on 50 questions

## Cohort

We fixed the evaluation at 50 unique MATH-500 test questions on November 9, 2026. The first 10 are the published fixed-budget pilot. The next 40 were selected before measuring their outcomes. The study reports the pooled 50-question results and identifies the contribution of the 40 additional questions. Sample size, budgets and policies stay fixed across both groups.

The dataset revision is `6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be`. Shuffle its test split in dataset order with Python's `random.Random(42).shuffle`, then take the first 50. The SHA-256 of the ordered identifiers is `4aa05ffb293f3bb49114743560b1cab682624708d7b4487ce64512f52fe369bb`. Each line contains `math500:` followed by the original `unique_id`, with UTF-8 encoding and a final newline.

## Methods and scoring

- **Fixed-budget CoT** runs frozen Qwen3-0.6B once per question at each reasoning cap, 256 and 768 tokens. Both use the model revision, seed and sampling settings in [the inference config](../configs/math500_full_answer_eval.json).
- **Frozen VoC and confidence-based early stopping** use the existing GSM8K-trained gain/cost and confidence models at λ = 0.1. Their weights stay fixed. Neither policy uses MATH-500 outcomes to choose an action.
- **SelfAssess** asks the same frozen model to choose one eligible action from the current state. It has a 64-token control-call allowance and pays for the tokens and time it actually uses.
- **Paired action comparisons** use a shared checkpoint of up to 256 reasoning tokens per question. Each eligible action gets two sampled outcomes. STOP proceeds to the final answer. CONTINUE, eligible VERIFY and RESTART each allow up to 512 additional reasoning tokens. All methods allow up to 4,096 final-answer tokens. Fixed CoT and the policy experiment use the same questions. Their prefix sampling schemes differ. See [the comparison config](../configs/math500_compare.json).
- **Accuracy and cost** are averaged over questions. For a frozen policy, first average its two selected-action repeats within each question. Missing or unparseable answers count as wrong. Runtime or grader errors require investigation before reporting. Record generated tokens, solver seconds, tool calls and controller overhead. Timing uses this Mac's MPS backend.
- **Diagnostics** use the saved pre-outcome predictions and paired rolls to measure action-value error, empirical interval coverage and regret relative to a sampled offline oracle. The question is the independent unit. With two repeats, oracle values and interval coverage are noisy.

The 50 questions are a held-out sample from a 500-question test set. The two fixed-budget scores from the first 10 were visible before the cohort was expanded. [Earlier pilot results](../README.md#math-500-fixed-budget-pilot)

[Completed results for the 50-question cohort](ZHUOWEI_MATH50_RESULTS.md)
