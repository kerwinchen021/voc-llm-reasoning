# voc-batch-5 — two more dev seeds for the primary candidate (pre-registered 2026-11-26 02:35 ET)

Night task (user 02:24: "今晚继续优化"). Approved direction: seed replication of the v60 frontier on the same card.
- GPU: RTX 4090 (Panfeng 62577003). Jobs: o70-4090-c (Original70, seeds 103317/103319) then voc-batch-5 (p64_c512 primary, p64_c448 secondary; same seeds).
- Rule: gate per (cohort, seed) cell, Δacc ≥ +0.10 pp and saving ≥ 50 % vs Original70 on the same card; report every cell; no selection, no tuning. Combined with voc-batch-4 this gives 6 seeds × 2 cohorts = 12 cells per variant on RTX 4090.
- Purpose: estimate how often a single seed fails on MMLU-Pro (the weak cohort) before the independent validation is sized.
