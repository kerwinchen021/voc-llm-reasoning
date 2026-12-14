# voc-batch-5 results (RTX 4090, new dev seeds 103317/103319) — 2026-11-26 09:50 ET

Runs complete with receipts OK: o70-4090-c 276/276, voc-batch-5 552/552. Pre-registered: BATCH5_PLAN.md (report every cell, no selection).

## New seeds only (4 cells)
| variant | Δ vs O70-4090 [CI] | saving | cells | MMLU-Pro 103317 / 103319 | TabMWP 103317 / 103319 |
|---|---|---|---|---|---|
| p64_c512 | +2.32 [−0.18, +4.77] | 54.4 % | 3/4 | −0.21 / +0.84 | +3.37 / +4.33 |
| p64_c448 | +2.59 [+0.05, +5.05] | 55.5 % | 4/4 | +0.42 / +1.47 | +3.37 / +4.33 |

## All six seeds on RTX 4090 (12 cells)
| variant | Δ [CI] | saving | cells | worst cell | min saving |
|---|---|---|---|---|---|
| p64_c512 | +2.73 [+1.09, +4.17] | 54.6 % | 11/12 | −0.21 (MMLU-Pro 103317) | 52.0 % |
| p64_c448 | +2.52 [+0.83, +3.95] | 55.7 % | 10/12 | −0.42 | 52.8 % |

Reading: TabMWP passes in every cell for both caps. On MMLU-Pro a single seed falls below +0.10 pp about once in six for c512 (twice for c448), which matches the ≈ 20 % per-seed miss rate expected from the 477-question noise (±2.2 pp per seed). The pooled effect is clearly positive (CI excludes 0). For the independent validation this argues for a pooled-seed decision or several times more MMLU-Pro questions per seed, not for another method change.
