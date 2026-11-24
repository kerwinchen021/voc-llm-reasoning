# ext-baselines-A — training-free external baselines, pre-registration (2026-11-24)

User request (11:40, 11-24): put prior/external work on the leaderboard, re-run their experiments in our
setting, report accuracy and cost. Scope chosen by the user: **all training-free methods first**;
training-required methods (Knowing When to Quit, LYNX, BELT, SelfBudgeter, BudgetThinker, …) later.

## Setting (identical to our own leaderboard rows)
- Qwen3-0.6B fp16, rev c1899de2…, weights sha f47f7117…; RTX 5090 (same card as Original70-5090).
- Dev cohorts only: MMLU-Pro 477 + TabMWP 623; seeds 103303, 103307, 103311, 103313 (4 400 pairs).
- Reference: Original70 on the same (question, seed) pairs (o70-5090 + o70-seeds outputs).
- Cost = generated tokens (probe tokens are billed); wall time recorded per component.
- Split: hold-out = `sha256("voc-matrix-holdout/"+id) % 5 == 0` (same as the matrix); the rest is selection.
- Sealed 105 formal questions and formal external tests are not touched.

## One GPU job, offline replay of every stopping rule
Per (question, seed): native thinking (default sampling, budget 1024), a full sampled answer after it,
a NoThinking answer, and greedy trial-answer probes `…\n</think>\n\nThe final answer is $\boxed{` (≤24 tokens,
per-token log-prob + entropy) at every paragraph end, every 64 tokens and at the end of thinking.
Because every method's decision only depends on these probes, all rules are replayed exactly on CPU
with their probe cost billed.

| family | paper | rule replayed | paper default | grid (dev-selection tuning) |
|---|---|---|---|---|
| s1 budget forcing | Muennighoff+ 2025 | stop at B, answer | — | B = 64…960 step 64 |
| DEER | Yang+ 2025 | probe at hesitation ("Wait"…) paragraph starts; stop if geometric-mean max-prob ≥ λ (Qwen3 setting) | λ = 0.95 | λ ∈ {.80,.85,.90,.95,.97,.99} |
| CoDE-Stop | 2026 (arXiv 2604.04930) | same trigger points; mean prob ≥ ramped threshold (0.95→0.9 after 1 step) or degeneration score Σ_{c_i<δ}(log(T_k/T_i)+1) ≥ τ | thr .95, rmin .9, steps 1, δ .55, τ 9.5 | thr × δ × τ (27) |
| Dynasor-CoT (Certaindex) | Fu+ 2025 | probe every I tokens; stop when last k answers agree | I = 64, k = 3 | I ∈ {64,128,192,256}, k ∈ {2,3,4} |
| Answer-convergence ES | Liu+ 2025 | probe at paragraph ends; stop after k identical answers | k = 10 | k ∈ {2,3,5,10} |
| HALT-CoT | 2025 | stop when entropy of the first answer token < θ | — | θ ∈ {.02,.05,.1,.2,.3,.5} |
| NoThinking | Ma+ 2025 | prefilled "Okay, I think I have finished thinking.</think>" | single sample | + majority vote over the 4 seeds (4× cost) |
| Self-consistency | Wang+ 2023 | majority vote over 4 seeds of Original70 and of native-full (4× cost) | — | — |
| ESC (early-stopping SC) | Li+ 2024 | native-full samples in seed order, windows of 2, stop at the first unanimous window | w = 2 | — |
| native-full / native-short | — | native thinking to 1024 then full / short answer (controls) | — | — |

Deviations stated up front: one shared probe format for all methods (papers differ slightly); DEER's
"think ratio" and the CoDE-Stop code could not be read here, so CoDE-Stop is a re-implementation from the
paper description; no method gets more than the 1024-token native thinking budget.

## Pre-registered reporting
1. **Paper default** (where the paper has one), no tuning.
2. **Tuned**: on the selection split, highest accuracy among configs with ≥ 50 % token saving vs Original70
   (tie → more saving); if none saves 50 %, the most accurate config, flagged "no saving". Hold-out reported once.
3. Same gate as our method: each of the 8 (cohort × seed) cells needs Δacc ≥ +0.10 pp and saving ≥ 50 %.
4. Every config in the grid is written to EXT_A_SCORES.json (failures included).

## Phase B (separate package, needs approval of its GPU time)
Generation-heavy training-free methods: BOSS (GENERATE/JUDGE under a shared budget), CoT2-Meta
(Direct/Decompose/Verify, UCB, 16-call budget, our own prompts since no code), ESC/early-stopping SC.
