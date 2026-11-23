# Selecting a shorter answer cap from a paid prefix

The earlier 400- and 512-question panels contain 307 applicable states
with measured 512- and 640-token options. Both options VERIFY and generate
a bounded RESTART only after a missing or non-option answer. The arithmetic
route and all four original Q actions stay in the deployed path.

We fit two ridge heads for the difference in correctness and generated
tokens between the two caps. The twelve features describe the answer
prefix through token 512, a bounded arithmetic check, repeated four-token
sequences and the earlier Q action. The regularization coefficient is 64.
A learned rule chooses the earlier cap if predicted correctness does not
decrease and predicted token cost decreases. Threshold and fixed rules
are selected on training questions under the per-seed +0.1-point accuracy
requirement. Each grouped fold retains both seeds of a question.

| Earlier panel | Held-fold seed effects, pp | Held-fold token saving | Other-panel fit seed effects, pp | Other-panel fit token saving |
| --- | ---: | ---: | ---: | ---: |
| 400 questions | +0.50, +1.00 | 49.30% | +0.25, +0.75 | 49.42% |
| 512 questions | +1.37, +0.59 | 48.39% | +2.54, +0.98 | 48.31% |

Fixed 640-token policies with the same arithmetic route save 48.92% and
47.98% on the two panels. Three of the five held-fold selectors keep that
fixed cap. The other-panel fit check uses the globally selected threshold
with the fitting panels swapped. Its point estimates describe development
transfer. The independently reserved 896-question run uses its frozen
640-token candidate, with no selective 512-token decisions.

Using observed correctness to choose between the measured arms gives
hindsight savings of 50.77% and 49.90% at the per-seed floor. These are
finite-sample limits for the recorded two-cap choices. The second panel
also motivates shortening costly CONTINUE steps. The earlier panels
contain 117 such fallback states before the extra arithmetic projection.
Their original continuations account for 58,978 generated tokens.

A separate exposure scan reserves 816 new MathQA questions whose choices
all use the same named unit. It preserves the displayed scalar magnitude
and states the unit explicitly in the question. These questions are
disjoint from the current 896 and can support a subsequent transfer test.

- [Grouped development audit](../outputs/stochastic-mathqa-selective-answer-cap-v1-development/AUDIT.json)
- [Other-panel fit check](../outputs/stochastic-mathqa-selective-answer-cap-v1-development/PANEL_TRANSFER.json)
- [Finite-sample cap analysis](../outputs/stochastic-mathqa-selective-answer-cap-v1-development/CAP_HEADROOM.json)
- [New question exposure audit](../research/stochastic_voc/mathqa-uniform-unit-extension-v1/EXPOSURE_AUDIT.json)
