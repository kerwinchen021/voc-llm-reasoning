# v64: hidden-state answer-confidence probe (2026-11-29 20:55 ET, offline on v64 GPU output)

Data: v64 job (GPU, prefill only, finished 20:34 ET) saved the residual-stream vector at the last token of every finished v63
sample (after its final / forced answer), layers L/2 and 3L/4. Settings covered: 0.6B L128/L256/L512 and 1.7B L256, each
T=0.3/0.6/1.0, 1,100 dev questions × 8 samples. (1.7B L512/L128 are still being sampled by v63c.)

Model: logistic regression on 32 PCA components of the two layers (PCA and weights fitted on the training fold only),
cross-fitted over two question folds (hash of question id). Every number is out-of-fold. Weighted vote = sum of p(correct)
per answer; weighted stop = draw samples one by one, stop when (top − runner-up) ≥ τ (min 2 samples, max 8).

Note: the "cheap" and "both" rows in HPROBE_ALL.json use the 8-sample agreement share as a feature even for K<8 and for the
stop rule, so they leak future samples; only K=8 is clean for them. The hidden-only rows below are clean.

| setting | AUC cheap → hidden | majority vote@8 | hidden-weighted vote @2 / @4 / @8 | hidden stop τ=0.8 (acc @ tokens) |
|---|---|---|---|---|
| 0.6B L128 T0.3 | 0.68 → 0.79 | 43.5 | 41.5 / 45.3 / **47.2** | 46.9 @ 1,929 |
| 0.6B L128 T0.6 | 0.77 → 0.80 | 43.6 | 41.1 / 44.3 / **47.7** | 47.2 @ 1,958 |
| 0.6B L128 T1.0 | 0.75 → 0.79 | 42.3 | 39.4 / 42.5 / **46.1** | 45.6 @ 2,039 |
| 0.6B L256 T0.3 | 0.65 → 0.80 | 45.8 | 43.0 / 47.8 / **49.0** | 49.2 @ 2,464 |
| 0.6B L256 T0.6 | 0.78 → 0.79 | 46.2 | 42.6 / 45.9 / **48.5** | 47.7 @ 2,575 |
| 0.6B L256 T1.0 | 0.79 → 0.80 | 44.6 | 42.1 / 44.2 / **48.1** | 48.1 @ 2,645 |
| 0.6B L512 T0.3 | 0.81 → 0.84 | 46.6 | 47.5 / 51.2 / **51.9** | 51.9 @ 3,703 |
| 0.6B L512 T0.6 | 0.72 → 0.84 | 48.7 | 47.0 / 52.4 / **52.7** | 53.0 @ 3,702 |
| 0.6B L512 T1.0 | 0.79 → 0.83 | 45.5 | 42.8 / 46.2 / **50.1** | 49.6 @ 3,956 |
| 1.7B L256 T0.3 | 0.75 → 0.90 | 50.3 | 51.6 / 53.7 / **55.1** | 54.6 @ 2,551 |
| 1.7B L256 T0.6 | 0.84 → 0.89 | 51.8 | 49.8 / 53.8 / **56.6** | 55.8 @ 2,564 |
| 1.7B L256 T1.0 | 0.84 → 0.89 | 51.4 | 47.8 / 53.4 / **55.8** | 55.0 @ 2,622 |

Findings
- Per-sample correctness is far more predictable from the hidden state than from cheap features (AUC 0.79–0.90 vs 0.65–0.84);
  strongest for 1.7B (0.89–0.90).
- Selection, not sampling, was the bottleneck: at K=8 the hidden-weighted vote beats majority vote by **+4.4 to +4.8 pp on 1.7B**
  and **+2.2 to +5.3 pp on 0.6B**, in every one of the 12 settings. (Cheap-feature weighting gave +0.6 to +1.5 pp.)
- Frontier: 1.7B L256 T0.6 hidden stop reaches **55.8% at 2,564 tokens** vs the 8-sample majority vote 51.8% at ~4,155 tokens
  (+4.0 pp with 38% fewer tokens). 0.6B with L=512 and the probe (52.7–53.0%) exceeds the 1.7B majority vote (51.8%).
- The coverage–vote gap (pass@8 ≈ 70–75% vs vote ≈ 44–52%) shrinks by roughly a fifth.
- Cost: the vector is the last-token residual of a pass the sampler already runs; in deployment it adds no generated tokens
  (here it was recomputed by a prefill because v63 did not save it).
- Caveats: development data; τ chosen post hoc from four values; the probe is trained per setting (transfer across settings
  and to held-out questions is the next test).

Implication for the laws: Law ① (value of another sample) should be stated for the *selector*, not only for majority vote:
with a calibrated selector the value of extra samples is larger, and Law ③'s frontier shifts up by ~3–4 pp at the same tokens.

## Update 2026-11-30 00:45 ET — transfer across temperature
Train the probe on the other two temperatures, test on the held-out one (questions still split by fold):

| setting | AUC same-T → other-T | hidden-weighted vote@8 same-T → other-T |
|---|---|---|
| 1.7B L256 T0.3 | 0.901 → 0.900 | 55.1 → 55.1 |
| 1.7B L256 T0.6 | 0.891 → 0.892 | 56.6 → 56.5 |
| 1.7B L256 T1.0 | 0.888 → 0.888 | 55.8 → 55.4 |
| 0.6B L512 T0.3 | 0.842 → 0.841 | 51.9 → 52.4 |
| 0.6B L512 T0.6 | 0.836 → 0.835 | 52.7 → 52.5 |
| 0.6B L512 T1.0 | 0.829 → 0.830 | 50.1 → 50.4 |

The probe transfers across sampling temperature with no loss (±0.5 pp), so the gain is not a per-setting fit. Next: transfer
across thinking caps and to held-out question sets; 1.7B L512/L128 hidden states are being collected (v64b, queued).

## Laws refit on all 18 settings (v63c finished 2026-11-30 00:17 ET) — LAWS_18settings_20261130.json
- Law 1: α = 0.36–0.44 (0.6B), 0.29–0.34 (1.7B); vote slope b = 0.029–0.055.
- Law 2: T* rises with k in all 6 (model, L): k=1 → 0.3 in 5/6; k=8 → ≥0.6 in 6/6. T=1.0 best in 6/48 cells, all 1.7B L512 with k≥3, by 0.1–0.5 pp.
- Law 3 (vote / agreement-stop frontier): 0.6B 0.086 + 0.0486 ln B (R² 0.95); 1.7B 0.088 + 0.0539 ln B (R² 0.96; was 0.185 + 0.041 ln B on 14 settings — the new 1.7B L128 points extend the frontier to 393 tokens).

## Update 2026-11-30 02:05 ET — generalisation beyond the training distribution (HGENERAL_*.json)
Hidden-only probe, 8-sample weighted vote vs majority vote on the *test* side.

**Across thinking caps (0.6B; train on one L, test on another; question folds disjoint)** — transfers fully.
Weighted vote beats majority vote in all 18 (train L, test L, T) pairs, by +2.0 to +5.5 pp; e.g. T=0.6, L128→L512:
53.6% vs 48.7% (in-setting probe: 52.7%). AUC 0.77–0.83 (in-setting 0.79–0.84).

**Across datasets (train on all questions of one dataset, test on the other)** — asymmetric.
| setting | MMLU-Pro → TabMWP: vote / weighted (in-domain) | TabMWP → MMLU-Pro: vote / weighted (in-domain) |
|---|---|---|
| 1.7B L256 T0.3 | 62.3 / **67.7** (68.7) | 34.8 / 34.4 (37.3) |
| 1.7B L256 T0.6 | 64.3 / **69.5** (71.3) | 35.4 / 35.2 (38.6) |
| 1.7B L256 T1.0 | 64.5 / **68.4** (71.3) | 34.2 / 34.6 (37.3) |
| 0.6B L512 T0.3 | 53.6 / **60.7** (62.1) | 37.4 / 38.6 (40.5) |
| 0.6B L512 T0.6 | 56.1 / **60.4** (61.8) | 38.9 / 38.8 (41.3) |
| 0.6B L512 T1.0 | 52.9 / **57.6** (58.0) | 36.0 / 37.7 (40.0) |
| 0.6B L256 T0.3 | 54.7 / **56.3** (57.3) | 34.3 / 35.0 (37.3) |
| 0.6B L256 T0.6 | 53.0 / **55.7** (56.7) | 37.4 / 35.6 (38.4) |
| 0.6B L256 T1.0 | 53.0 / **57.6** (57.5) | 33.7 / 32.9 (36.5) |

- A probe trained on MMLU-Pro mathematics transfers to TabMWP almost at in-domain level (+1.7 to +7.1 pp over vote).
- A probe trained on TabMWP does not transfer to MMLU-Pro (AUC 0.70–0.78 vs 0.80–0.89 in-domain; weighted vote within
  −1.8 to +1.8 pp of the vote). Training on the harder, more varied set generalises; the reverse does not.
- In-domain gains on MMLU-Pro alone are +1.0 to +4.1 pp, on TabMWP alone +2.6 to +8.5 pp.
- Implication: the selector is reliable across temperature and thinking cap, but its training data must cover the target
  domain (or a harder superset). For the paper: report the probe as trained on a mixed pool and state the asymmetry.

## Update 2026-11-30 02:50 ET — all 18 settings (v64b added 1.7B L128 and L512)
| setting | AUC cheap → hidden | majority vote@8 | hidden-weighted vote @2 / @4 / @8 | hidden stop τ=0.8 / τ=1.2 |
|---|---|---|---|---|
| 1.7B L128 T0.3 | 0.81 → 0.87 | 47.9 | 47.9 / 51.2 / **52.2** | 52.0 @ 1,999 / 52.0 @ 2,292 |
| 1.7B L128 T0.6 | 0.71 → 0.87 | 48.4 | 47.0 / 52.0 / **53.3** | 52.7 @ 2,021 / 53.5 @ 2,333 |
| 1.7B L128 T1.0 | 0.79 → 0.86 | 46.6 | 44.9 / 49.5 / **51.5** | 50.7 @ 2,072 / 51.6 @ 2,379 |
| 1.7B L512 T0.3 | 0.69 → 0.91 | 51.8 | 51.5 / 56.0 / **57.3** | 56.7 @ 3,710 / 57.1 @ 4,253 |
| 1.7B L512 T0.6 | 0.84 → 0.91 | 51.7 | 50.1 / 56.1 / **59.4** | 59.3 @ 3,745 / 59.5 @ 4,321 |
| 1.7B L512 T1.0 | 0.69 → 0.90 | 52.0 | 51.4 / 55.6 / **57.8** | 57.6 @ 3,743 / 57.7 @ 4,290 |

- All 18 settings: hidden-weighted vote@8 beats majority vote by +2.2 to +5.3 pp (0.6B) and +4.2 to +7.7 pp (1.7B). AUC 0.79–0.91.
- Best: 1.7B L512 T0.6, 59.4% (vote 51.7%). Cheapest strong point: 1.7B L128 T0.6 stop τ=0.8, 52.7% at 2,021 tokens —
  above every 1.7B majority-vote configuration (max 52.1%), at ~half their tokens.
- The gain grows with model reliability and thinking length (1.7B L512 largest), i.e. a better reasoner leaves more value in
  selection than in extra samples.

## Update 2026-11-30 13:45 ET — one probe per model; Law 3 under a learned selector (HPOOL_*.json)
One probe per model, pooled over its 9 (L, T) settings, cross-fitted by question (same split for every setting). It matches or
beats the per-setting probes (1.7B AUC 0.87–0.92; 0.6B 0.79–0.85; 8-sample weighted vote 1.7B 52.5–59.3%, 0.6B 45.6–53.4%).

Selector frontier = upper envelope over all settings × {weighted vote at K=1,2,4,8, weighted stop at τ ∈ {0.3,…,3.0}}
(an envelope over configurations, the same construction as the majority-vote frontier; no single τ is picked):
- 0.6B: A(B) = −0.073 + 0.0745 ln B (R² 0.98), +5.2 pp per doubling (majority-vote frontier: +3.4).
- 1.7B: A(B) = −0.018 + 0.0736 ln B (R² 0.96), +5.1 pp per doubling (majority-vote frontier: +3.7).
- At 2,000 tokens: 1.7B 49.8% → 54.1%, 0.6B 45.5% → 49.3% (law values). 1.7B reaches 51.1% at ~1,040 tokens (two samples,
  L=256, weighted) and 54.4% at ~1,740 tokens — above every 1.7B majority-vote configuration (max 52.1% at 3,718 tokens).
- Reading: the learned selector does not just shift the frontier, it steepens it — compute becomes more valuable once the
  system can tell which sample to trust. This is the paper's Law 3 stated for the selector.
