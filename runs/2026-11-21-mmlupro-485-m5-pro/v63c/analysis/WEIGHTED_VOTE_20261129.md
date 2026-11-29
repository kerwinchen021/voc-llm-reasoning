# Learned weighted voting and stopping (offline, 2026-11-29 16:45 ET)

Data: v63 grid stages already finished (0.6B L128/256/512; 1.7B L256, L512 T0.3/0.6), 1,100 dev questions, K=8 samples each,
forced short answer when no `\boxed{}`. Per-sample correctness model: logistic regression on cheap features
[forced, closed think, log think tokens, log answer tokens, share of samples agreeing so far, no answer], cross-fitted over
two question folds (hash of id), so every number is out-of-fold.

**Weighted vote** = sum of p(correct) per answer. **Weighted stop**: draw samples one at a time, stop when
(top score − runner-up) ≥ τ (minimum 2 samples), else at 8.

## Fixed-K vote vs weighted vote (accuracy %)
| setting | K=2 | K=4 | K=8 |
|---|---|---|---|
| 1.7B L256 T0.3 | 44.4→46.5 | 47.9→48.8 | 50.3→50.9 |
| 1.7B L256 T0.6 | 42.6→44.3 | 49.6→50.7 | 51.8→52.5 |
| 1.7B L256 T1.0 | 41.8→41.9 | 48.4→49.5 | 51.4→52.9 |
| 1.7B L512 T0.3 | 44.1→46.6 | 49.3→50.4 | 51.8→52.8 |
| 1.7B L512 T0.6 | 43.3→44.2 | 48.8→48.7 | 52.4→53.0 |
1.7B: +0.6 to +2.5 pp almost everywhere. 0.6B: mixed (−1 to +1 pp).

## Adaptive stopping, 1.7B L256 (accuracy % @ mean tokens/question)
| rule | T0.3 | T0.6 | T1.0 |
|---|---|---|---|
| 8-vote (weighted) | 50.9@4151 | 52.5@4155 | 52.9@4164 |
| agree-stop m=2 | 49.2@1525 | 50.6@1577 | 49.9@1581 |
| agree-stop m=3 | 49.9@2421 | 52.3@2491 | 51.6@2528 |
| weighted stop τ=1.2 | 50.8@2332 | 51.5@1641 | 52.3@2340 |
| weighted stop τ=1.6 | 50.6@2645 | **52.6@2109** | 52.6@2541 |

- 1.7B, T=0.6: weighted stop τ=1.6 matches the 8-sample vote (52.6 vs 52.5) at **51% of the tokens**, and beats agree-stop m=3
  (52.3 @ 2,491) with 15% fewer tokens. Small but consistent frontier gain for law ③.
- 0.6B: no gain over agree-stop; its per-sample confidence features are too weak (consistent with v62: weaker model ⇒
  noisier value estimate ⇒ less to gain from selection).
- τ is not well calibrated across settings (1.7B L512 T0.3 overshoots), so the paper should present τ chosen on the
  train fold, not one global constant.

Interpretation for the laws: the coverage–vote gap (~72% vs ~50%) is a *selection* problem; cheap confidence closes ~1–2 pp of
it. v64 (queued, prefill only) collects end-of-answer hidden states to test whether a learned probe closes more.
