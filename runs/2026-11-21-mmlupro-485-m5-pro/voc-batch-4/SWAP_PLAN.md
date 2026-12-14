# voc-batch-4 — v60 frontier on RTX 4090 + low-confidence resample (pre-registered 2026-11-25 15:55 ET)

User 15:35: "继续，可以用 GPU". Two questions, one GPU job (p64 caps 416/448/512 × 4 dev seeds on RTX 4090):

## A. Hardware replication of the v60 frontier
Original70 shifts by +0.6…+2.3 pp when only the card changes (5090→4090). Does v60 still pass on the new card?
Reference: Original70 on the same RTX 4090 (o70-4090-a/b, same 4 seeds). Gate per (cohort, seed) cell, 8 cells:
Δacc ≥ +0.10 pp and generated-token saving ≥ 50 %. Reported for all three caps; no selection on 4090 data.

## B. Low-confidence resample ("swap2"), rule frozen on RTX 5090 data
Run v60 once; if the mean log-prob of its answer tokens is below T, run one more v60 sample (next seed in the
cyclic order 103303→103307→103311→103313→103303) and keep the answer with the higher mean answer log-prob;
both samples are billed. Selected on the 5090 selection split (sha256 hold-out rule), grid base ∈ {c416, c448} ×
resample quantile ∈ {0, 2, 4, 6, 8, 10 %}, maximising selection worst-cell Δ subject to selection min-cell saving
≥ 50.5 %: **base p64_c416, resample the lowest 2 % (T = absolute threshold in SWAP_SELECTION_5090.json)**.
5090 result: all 8 cells pass (worst +0.21 pp, min saving 51.4 %) vs plain c416 7/8 (worst +0.00); hold-out worst
+0.00 pp — the gain is small and needs this independent check.
On 4090: primary = frozen absolute T; secondary = the 2 % quantile of 4090 answer log-probs (unlabelled).
Success = 8/8 cells with the frozen rule. Everything else (other quantiles, c448 base) is reported, not selected.
