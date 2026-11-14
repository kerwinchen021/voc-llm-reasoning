# Idea: Learn when further reasoning is worth its tokens

Professor-facing research brief · 14 November 2026 · preliminary evidence

## Intuition

A database query optimizer predicts both an execution plan's benefit and the resources it will consume. A reasoning controller faces a related choice: should it finalize the current answer, or spend another block of computation? High confidence alone is insufficient. A wrong partial solution may be recoverable, while a correct one can become wrong after unnecessary reasoning.

We want a lightweight controller to predict the incremental value of continuing from the *same reasoning prefix*. It should allocate tokens to recoverable errors and finalize states where additional reasoning is unproductive or harmful. The backbone stays frozen; the primary experiment changes only the stopping rule.

This is a candidate mechanism for improving inference efficiency. Prior work already studies compute-aware control; our contribution must be demonstrated through action-specific paired learning and careful evaluation, rather than merely introducing a token penalty.

## From constrained inference to a stopping decision

Let s be the question, generated prefix and remaining budget. Let Y_stop and Y_cont be binary correctness outcomes when finalizing now or following a specified continuation policy. Let T include all reasoning and final-answer output tokens.

$$
\max_{\pi}\; \mathbb E[Y_\pi]\quad\text{subject to}\quad\mathbb E[T_\pi]\le B.
$$

For a Lagrange multiplier λ≥0, the corresponding policy objective is:

$$
J_\lambda(\pi)=\mathbb E[Y_\pi]-\lambda\mathbb E[T_\pi]/1024.
$$

At an identical prefix, define rescue probability r(s)=P(Y_stop=0,Y_cont=1 | s) and spoil probability d(s)=P(Y_stop=1,Y_cont=0 | s). Then the difference in expected correctness is exactly:

$$
\Delta p(s)=\mathbb E[Y_{cont}-Y_{stop}\mid s]=r(s)-d(s).
$$

The incremental value estimate is:

$$
\widehat{\Delta Q}_\lambda(s)=\hat r(s)-\hat d(s)-\lambda\widehat{\Delta T}(s)/1024.
$$

Continue for one chunk when this value exceeds a threshold τ calibrated on independent validation data; otherwise finalize. Repeat until the cap or natural completion. The current implementation estimates future fixed-cap outcomes and replans after each chunk; it is an approximation to optimal sequential control, not an exact Bellman solution.

The separate rescue/spoil probabilities depend on how stochastic continuations are paired. Their difference identifies the expected action effect under the declared rollout protocol; we do not interpret one sampled pair as a deterministic causal label for a question. Repeated action rollouts are the next step.

For a finite-horizon policy, the conceptual dynamic program is Q(s,continue)=−λ E[ΔT_chunk]/1024 + E[V(s′)] and Q(s,stop)=E[Y_stop]−λ E[T_final]/1024. Learning good state values and remaining full-token costs is the hard part; the penalty alone does not solve it.

## Architecture

![Paired stopping architecture](../../paper/icml2027/figures/architecture.png)

Offline: collect same-prefix STOP/CONTINUE outcomes, keep all checkpoints from a question in one split, fit four-outcome probabilities and cost estimates, select thresholds only on validation. Online: causal features → value difference → STOP or one additional 128-token chunk. The current model is a lightweight multinomial logistic head; richer frozen prefix representations and repeated labels are proposed work.

## Current best evidence, with its comparator

There is no single controller that is best at every token budget. The primary current checkpoint is the validation-selected cap-384 policy. A cap-640 policy has higher absolute accuracy but consumes substantially more tokens. No “best” label implies superiority to every baseline.

| Policy on the same 512 new questions | Correct | Accuracy | Mean full tokens | Interpretation |
| --- | ---: | ---: | ---: | --- |
| Paired VoC, cap 384 | 391 | 76.37% | 558.94 | Primary checkpoint |
| Fixed384 | 389 | 75.98% | 569.68 | 1.89% token saving; +0.39 pp |
| Prior predicted-cost VoC, cap 384 | 367 | 71.68% | 397.90 | New policy gains 4.69 pp but spends 40.47% more |
| Paired VoC, cap 640 | 407 | 79.49% | 804.10 | Highest measured accuracy among selected VoC policies |
| Confidence baseline, cap 640, threshold .95 | 409 | 79.88% | 751.10 | Post-hoc full-grid reference; stronger than this VoC point |

The primary accuracy difference versus Fixed384 has paired 95% CI [−0.20,+1.17] pp; the token saving has CI [1.04,3.02]%. A positive point estimate is not proof of higher population accuracy.

| Three requested experiments | Present result | Evidence status |
| --- | --- | --- |
| E1: equal accuracy | At 75%, VoC needs 518.00 tokens versus 503.09 for the full baseline grid: 2.96% more | Descriptive matching on test; target not achieved |
| E2: equal tokens | At 600 tokens, VoC 76.89%, validation-selected baseline 76.29%; full-grid baseline 77.15% | +0.60 pp against selected menu; −0.26 pp against post-hoc stronger reference |
| E3: budget-performance relationship | Six measured caps form a supported token-accuracy frontier | No validated cross-model law or independently measured latency surface yet |

The deployment mixtures frozen at a validation target of 600 tokens use 574.69 vs 594.29 tokens on test, with 76.48% vs 76.24% accuracy. The 3.30% token saving is supported by its interval [1.48,5.04]%; the +0.24 pp accuracy gap is uncertain [−1.19,+1.80] pp.

![All measured operating points and comparator frontiers](../../artifacts/paired-flip-stopping-20261113/01-token-frontiers.png)

![Quality matching and frozen recipes](../../artifacts/paired-flip-stopping-20261113/02-matched-quality.png)

## Why the effect is still modest

The new policy stops 27/512 questions at the first checkpoint; the old policy stops 455/512. Continuing more often restores accuracy. However, first-checkpoint rescue AUC is only 0.501, whereas spoil AUC is 0.679. The controller still cannot reliably identify which currently wrong states will benefit from more reasoning.

We should improve the training signal before increasing the stopping aggressiveness. Repeated same-prefix rollouts can reduce sampling noise. Frozen semantic state features may detect whether an error is repairable. A calibrated estimate of full final-answer length can protect against long-tail costs. These are hypotheses to test with same-feature baselines and independent validation.

## What would make this a convincing paper?

1. A reproducible advantage over the strongest validation-selected baseline at preregistered token budgets, with non-inferiority or superiority intervals as appropriate.
2. Replication on at least two model families and two datasets; all methods use the same engine within each comparison.
3. Ablations isolating paired labels, rescue/spoil decomposition, semantic state features, cost prediction and calibration.
4. Mechanistic evidence: lower decision regret, better rescue ranking, fewer missed recoveries, and explicit failure cases.
5. Honest response surfaces built from measured two-dimensional sweeps, with held-out interpolation checks; no imposed U-shaped geometry.

Working goals are roughly 20%+ token savings at preserved accuracy or 3-5 pp at equal tokens. They are research aspirations, not current results or acceptance guarantees.

## Sources and provenance

Current evidence: [512-question report](https://github.com/kerwinchen021/voc-llm-reasoning/blob/panfeng-jiang/artifacts/paired-flip-stopping-20261113/RESULTS.md), [validation lock](https://github.com/kerwinchen021/voc-llm-reasoning/blob/panfeng-jiang/artifacts/paired-flip-stopping-20261113/validation-lock.json), [measurements](https://github.com/kerwinchen021/voc-llm-reasoning/blob/panfeng-jiang/artifacts/paired-flip-stopping-20261113/measurements.csv). Data commit 544c844; validation lock 07b3eb2; executed code 69afa9e.

Research context: [Knowing When to Quit](https://proceedings.mlr.press/v306/davidov26a.html), [CoT²-Meta](https://arxiv.org/abs/2603.28135), [Training Compute-Optimal Language Models](https://arxiv.org/abs/2203.15556), [Scaling LLM Test-Time Compute](https://arxiv.org/abs/2408.03314).
