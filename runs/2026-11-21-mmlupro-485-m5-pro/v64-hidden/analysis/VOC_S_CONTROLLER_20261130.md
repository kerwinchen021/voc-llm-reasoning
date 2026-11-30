# VoC-S: a learned, per-question stochastic VoC controller (2026-11-30 19:00 ET, offline on v63 samples)

**Why:** in v60 the trained value network is consulted on 0.1% of questions. VoC-S puts a trained network on the decision path
of every question, and its actions are exactly the paper's computations: finalize, continue thinking, draw a fresh stochastic
sample, cross-check by weighted agreement.

**Model.** Frozen reasoner (Qwen3-0.6B / 1.7B). Learned part = one hidden-state value probe per model (logistic regression on
48 PCA components of the last-token residual stream at layers L/2 and 3L/4; pooled over the model's 9 (L,T) settings;
cross-fitted by question, so every number is out-of-fold).

Per question:
1. Draw a cheap first answer (thinking cap 128 or 256, T=0.3). Probe → p₁ = P(correct).
2. **STOP** if p₁ ≥ θ (finalize).
3. Otherwise **CONTINUE**: draw an answer with a longer thinking cap (256 or 512, T=0.3), add it to a probe-weighted vote.
4. Then **RESAMPLE** (stochastic restart) at T=0.6 (Law 2: diversity pays once several samples are drawn), one at a time,
   until the leading answer's summed probability exceeds the runner-up by τ (**STOP**) or M samples are used.
Budget knobs θ, τ, M and the ladder (128→256, 128→512, 256→512) trace an accuracy–token frontier.
Offline simulation is faithful to online execution: samples are independent draws and the hidden state is the one the
sampler produces at the end of each answer.

**Usage of the trained network:** consulted on 100% of questions (it decides stop/escalate for every first answer);
it escalates 45–99% of questions depending on budget, and weights every final vote.

**Nested result (configuration chosen on one question half, evaluated on the other; both directions averaged),
accuracy at a token budget vs the best fixed strategy (single sample / majority vote at any (L,T,K) / fixed escalation that
stops when two answers agree):**

| budget (tokens/q) | 1.7B VoC-S | 1.7B best fixed | Δ | 0.6B VoC-S | 0.6B best fixed | Δ |
|---|---|---|---|---|---|---|
| ≤ 600 | 45.1 @579 | 43.9 @519 | +1.2 | 39.7 @587 | 39.0 @450 | +0.8 |
| ≤ 800 | 49.2 @792 | 43.9 @647 | +5.3 | 41.1 @765 | 41.8 @702 | −0.7 |
| ≤ 1,000 | **51.7 @995** | 43.9 @647 | **+7.8** | 43.7 @970 | 41.8 @702 | +1.9 |
| ≤ 1,500 | 54.1 @1,480 | 50.1 @1,424 | +4.0 | 46.1 @1,400 | 44.4 @1,321 | +1.7 |
| ≤ 2,000 | 55.2 @1,896 | 50.5 @1,998 | +4.7 | 47.3 @1,763 | 44.3 @1,594 | +3.1 |
| ≤ 3,000 | 57.1 @2,892 | 51.0 @2,021 | +6.1 | 48.7 @2,549 | 44.3 @1,594 | +4.4 |

(Non-nested envelope, GATED_*.json, is within ~0.5 pp of these.) Development data (1,100 questions, MMLU-Pro math + TabMWP,
free-form \boxed{} answers). Not directly comparable with v60, which uses the 4-option late choice.

**Next:** (1) the same controller on the v60 path (first answer = v60's 64-token answer; escalate with the probe) needs answer-end
hidden states for v60 outputs — one prefill job (~30 min); (2) preregistered validation on fresh questions; (3) Qwen3-4B.
Code: `hpool_dump.py` (probe + dumps), `gated.py` (envelope), `gated_nested.py` (nested check).

**2026-11-30 evening.** VoC-S is now the paper's main model (v84: intro paragraphs 1–2, contribution list, abstract, and a
paragraph in Section 7). Figure: research-site-handoff/voc/assets/replays/method-20261130/fig_vocs.png
(script research-site-handoff/voc-homepage-20261129/scripts/fig_vocs.py). Deltas recomputed from fold means
(0.6B ≤3,000: +4.4, not +4.5; lowest escalation rate 44.5% → reported as 45–99%).
