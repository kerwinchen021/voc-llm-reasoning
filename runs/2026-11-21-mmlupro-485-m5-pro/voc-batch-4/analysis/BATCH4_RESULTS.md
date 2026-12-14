# voc-batch-4 results (RTX 4090, 4 dev seeds, vs Original70 on the same RTX 4090) — 2026-11-25 23:55 ET

Run: 1,656/1,656 files, receipts OK. Rules: SWAP_PLAN.md (pre-registered 15:55). Gate per cell: Δacc ≥ +0.10 pp and saving ≥ 50 %; 8 cells = 2 cohorts × 4 seeds. 95 % paired bootstrap CI over questions.

## A. Hardware replication of the v60 frontier
| variant | Δ vs O70-4090 [CI] | saving | cells | worst cell | min saving | hold-out Δ / cells |
|---|---|---|---|---|---|---|
| p64_c512 | **+2.93 [+1.02, +4.75]** | 54.7 % | **8/8** | +0.21 | 52.0 % | +3.06 / 8/8 |
| p64_c448 | +2.48 [+0.57, +4.27] | 55.8 % | 6/8 | −0.42 | 52.8 % | +2.95 / 7/8 |
| p64_c416 | +2.23 [+0.30, +4.09] | 56.4 % | 7/8 | −1.26 | 52.6 % | +2.95 / 6/8 |

Cap 512 passes every cell on a second GPU type (it was also 8/8 on RTX 5090); 448 and 416 miss one or two MMLU-Pro cells (seeds 103303/103313). Gains are smaller than on the 5090 (+2.9 vs +4.1 pp) because Original70 itself is 0.6–2.3 pp more accurate on the 4090. TabMWP +2.2…+5.5 pp in every cell; MMLU-Pro is the weak cohort (−1.26…+2.10).

## B. Frozen low-confidence resample (swap2: p64_c416, resample lowest 2 %, T = −0.29605)
Pre-registered success = 8/8 with the frozen rule. **Result: 7/8 — not replicated.** MMLU-Pro seed 103303 stays negative (−1.05 pp). Overall it adds only +0.09 pp at −0.8 pp saving. The unlabelled-quantile variant gives the same answer. On c512 it lowers saving and drops two hold-out cells; on c448 it changes nothing. Conclusion: drop swap2; keep p64_c512 as the primary candidate.
