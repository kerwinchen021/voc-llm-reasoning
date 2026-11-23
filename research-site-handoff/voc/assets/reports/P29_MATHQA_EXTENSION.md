# Larger independent MathQA comparison

896 questions × two seeds, 3,584 policy outputs regraded. The frozen strategy uses an answer cap of 640 tokens and VERIFY followed by RESTART when VERIFY returns no legal option.

| Policy | Accuracy | Generated tokens per question | Measured seconds per question |
| --- | ---: | ---: | ---: |
| Original70 | 63.34% | 936.59 | 6.498 |
| Selected policy | 63.95% | 496.22 | 3.383 |

The paired change is +0.61 pp [-1.84, +3.12], with seed effects +1.45, -0.22 pp. The strategy saves 47.02% of generated tokens and 47.95% of measured time. Time includes the observed routing and projection index construction.

A peer reported local Metal work during part of collection. The wall-time result describes this observed schedule. Observed time saving is 45.49% over 320 questions before the reported peer start, 55.91% over 96 questions within the reported peer window, 54.58% over 144 questions after the first peer window and before the follow-up, 42.75% over 232 questions after the reported follow-up exit.

Conditional RESTART runs on 37 states where VERIFY returns no legal option and yields 4 correct answers at a cost of 2,497 generated tokens. The arithmetic-only row retains each measured original outcome when the arithmetic gate abstains. Relative to arithmetic alone, the bounded finalization path saves 164.0 generated tokens per question with an accuracy change of -0.89 points.

Fallback forecast WAPE is 28.41% at the query and 19.76% after the observed prefix and selected Q action.

On 597 fallback questions, the two post-Q upper reservations target 90% coverage over both seeds. The constant-margin rule covers 91.96% at 1048.4 reserved tokens per draw. The scaled margin covers 91.29% at 1059.5 reserved tokens.

Total submitted input plus generated output falls by 30.42% with a paired 95% interval of [27.10, 33.78] percent. This counts resubmitted contexts on every model request. The finalization suffix after a fresh restart is bounded using the two supported stop conditions.

With numbers masked, 636 questions have word-trigram Jaccard similarity of at least 0.85 to some author-training or other evaluation question. In the 260-question lower-overlap subset, the accuracy difference is +3.46 points [-1.34, +8.33], with 48.41% generated-token savings.

In a separate reconstruction of earlier terminal branches, the RESTART-minus-VERIFY correctness difference has repeat correlation 0.79 on the same prefixes. Routing to RESTART after an invalid VERIFY recovers 5 answers across 34 additional calls, costing 1.13 additional tokens per question across the earlier panel.

- [Registration](../research/stochastic_voc/mathqa-official-validation-extension-v1/REGISTRATION.json)
- [Whole-path regrading and cost audit](../outputs/stochastic-mathqa-official-validation-extension-v1-metal/AUDIT.json)
