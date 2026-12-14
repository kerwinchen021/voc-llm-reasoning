# Development checks for shorter finalization and safer arithmetic

On the two earlier MathQA panels, the three-cap policy proposes ending
at 512 answer tokens or extending a 640-token answer to 768. The features
come from the paid prefix and original Q action. Separate ridge heads
predict changes in correctness and generated tokens against the
640-token cascade. Selection searches a token price and two confidence
margins on training questions. The accuracy floor is +0.1 points for
each seed in the fitting panels.

| Earlier panel | Fitted token saving | Held-fold token saving | Held-fold accuracy gains by seed, pp |
| --- | ---: | ---: | ---: |
| 400 questions | 50.36% | 49.80% | +0.50, +0.00 |
| 512 questions | 49.46% | 48.57% | +1.37, +1.37 |

When the 512-question panel alone selects the rule, it saves 50.70% on the
other panel and changes its seed accuracies by 0.00 and −0.75 points. When
the 400-question panel selects the rule, the other panel shows +2.15 and
+0.78 points with 49.37% token savings. This transfer test leaves the
three-cap rule as development evidence.

The projected arithmetic route lost 15 correct answers versus Original70
on each seed of the 896-question study. A replacement proposes a
quantity alignment from the text and arithmetic template before checking
the options. It keeps a value only when every equally well-supported
alignment yields the same scalar. On the two older panels this offered
61 and 67 eligible proposals. The fitted change left the 400-question
results unchanged and increased 512-question savings from 47.98% to
48.26%, while lowering its accuracy gain from 1.56 to 1.17 points. The
stronger structural filter provided little operating-point improvement.

All fits and selections use the earlier development panels. The completed
896-question result motivates the experimental questions.

- [Three-cap development audit](../outputs/stochastic-mathqa-three-cap-v1-development/AUDIT.json)
- [Operand-alignment development audit](../outputs/stochastic-mathqa-projection-alignment-v1-development/AUDIT.json)
- [896-question cost and accuracy decomposition](P39_MATHQA_ACCURACY_AND_TOKEN_GAPS.md)
