# v61 per-step VoC — the original design, plus the scaling law built on it (pre-registered 2026-11-27 ~02:00 ET, before any model run)

User instruction (2026-11-27 01:04): v60 forces an answer at a fixed step; the project requires a **policy decision at every step**,
and the scaling law must be built on that. Re-run tonight. GPU: queue after the independent validation (user choice).

## What changes vs v60
v60 = fixed schedule (think 64 → force answer ≤512 → rule-based repair/restart). v61 = at every checkpoint t ∈ {64, 128, 256}
a learned controller chooses among **STOP** (answer now, v60's answer path), **VERIFY** (self-check cue + 64 more thinking tokens,
then answer; only while thinking is open), **RESTART** (fresh seed, 64-token prefix, answer; abandoned prefix charged) and
**CONTINUE** (think to the next checkpoint). STOP at 64 is exactly v60, so v60 is a column of the same run.

## Data (counterfactual tables; collector run_v61_collect.py, package panfeng-voc-v61-collect.zip sha256 862b1c27…)
Every action is executed at every checkpoint for every (question, seed):
- dev cohorts MMLU-Pro 477 + TabMWP 623, seeds 103303 and 103307 (same as Original70 runs o70-4090-a on RTX 4090);
- training pool: 512 TabMWP **train** free-response items → numeric MC (free2mc v3), none in dev or validation sets
  (study/train-tabmwp-free.jsonl, sha256 96cfa6b2…).
Order: dev seed 103303 → training pool → dev seed 103307 (partial results usable early). 170 batches of 16.
The sealed 105 formal questions and the fresh-validation-v1 sets are not touched.

## Controller (same recipe as Original70, new state and actions)
Features: the 10 original prefix features (+ log t) and per-token log-prob / entropy summaries of the thinking prefix.
Target: utility = correct − λ · total generated tokens / 1024, λ = 0.1 (primary). CONTINUE target by fitted-Q iteration.
5 bootstrap linear heads per action; loss = squared error + 0.2 × pairwise logistic ranking loss; 300 epochs; heads averaged.

## Policies (evaluated by exact expectation; 2-fold cross-fitting by question on the dev cohorts)
greedy (argmax), Softmax(T) for T ∈ {0.02, 0.05, 0.1, 0.2, 0.5}, v60 (STOP@64), hindsight oracle (upper bound; inflated by single-sample noise).
Primary: greedy per-step controller at D = all, B = 3. Gate per (cohort, seed) cell vs Original70: Δacc ≥ +0.10 pp and ≥ 50 % saving;
also reported vs v60 (same run).

## Scaling law (the paper's question, now on the per-step policy)
Grid: training questions D ∈ {32, 64, 128, 256, 512, 1024}, budget B = number of usable checkpoints ∈ {1, 2, 3},
reliability ρ = training-side out-of-fold advantage RMSE. Reported:
1. controller value vs D: regret to the oracle as a power law in D, per B;
2. randomness: net utility of the best Softmax over greedy at each (D, B), and the decomposition (correction − sacrifice);
3. T* = f(log D, B, ρ): fitted on two budgets, predicting the third (leave-one-budget-out), regret vs greedy.
A scaling law is claimed only if (1) shows a stable monotone fit across B and (3) beats greedy on held-out budgets.

## Amendment (2026-11-27 ~03:00 ET, still before any model run)
A no-GPU preview on the ext-A probe data (analysis/preview_perstep_probes.py, PREVIEW_PERSTEP_PROBES.json) showed that a
trial answer's confidence is the most informative cheap state signal, while a short answer is a poor STOP action
(probe-only frontier: 38.0 % at 547 tokens vs v60 43.2 % at 334). The collector therefore also records, at every checkpoint,
a greedy <=24-token trial answer with log-probs (feature only; v61's STOP stays v60's answer path). Two controllers are
reported: prefix-only (no extra cost) and probe-informed (probe tokens at every visited checkpoint are charged).
Primary remains the prefix-only greedy controller; the probe-informed one is the pre-specified secondary.
