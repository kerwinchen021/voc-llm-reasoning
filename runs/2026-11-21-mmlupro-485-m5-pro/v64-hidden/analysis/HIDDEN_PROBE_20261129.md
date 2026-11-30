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
