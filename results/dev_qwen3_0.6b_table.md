### Qwen3-0.6B — 4400 rows (out-of-fold)

| Method | Accuracy (%) | Avg tokens | Δ acc vs ref (pp) | Token saving vs ref | Cells won |
|---|---:|---:|---:|---:|---:|
| Reference | 39.25 | 725 | 0.00 | 0.0% | — |
| No early exit (base CoT) | 43.32 | 334 | +4.07 | 54.0% | 8/8 |
| Fixed cap 128 | 30.32 | 192 | -8.93 | 73.5% | 0/8 |
| Fixed cap 256 | 37.91 | 273 | -1.34 | 62.4% | 4/8 |
| Fixed cap 320 | 39.14 | 297 | -0.11 | 59.1% | 4/8 |
| Ours · accuracy-first (λ=0.05) | 43.11 | 318 | +3.86 | 56.2% | 7/8 |
| Ours · balanced (λ=0.2) | 42.89 | 286 | +3.64 | 60.6% | 6/8 |
| Ours · token-first (λ=0.4) | 40.82 | 232 | +1.57 | 68.0% | 4/8 |
| Ours · selected: ≥ ref + 0.5 pp, fewest tokens | 42.89 | 286 | +3.64 | 60.6% | 6/8 |

Cells won = (dataset × seed) cells where accuracy is ≥ 0.1 pp above the reference AND tokens are ≥ 50% lower.
