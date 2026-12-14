# Independent MathQA validation-split replication

512 questions, two new seeds, 2,048 independently regraded policy outputs. The selected policy uses a 768-token finalization limit and bounded VERIFY.

| Policy | Accuracy | Generated tokens per question | Measured seconds per question |
| --- | ---: | ---: | ---: |
| Original70 | 64.26% | 920.99 | 7.080 |
| Arithmetic-only control | 67.29% | 669.22 | — |
| Full candidate | 66.50% | 523.83 | 3.876 |

Accuracy changes by +2.25 points [-0.29, +4.88] with seed effects +2.93, +1.56 points. The rule saves 43.12% of output [39.10, 47.04] and 45.25% of measured time [39.91, 50.14]. The 95% paired intervals resample hardware batches with both seeds together.

Another experiment used Metal during part of the measurement period. The paired batches measure elapsed time under this local schedule.

Measured savings are 40.22% over 216 earlier questions and 48.53% over 288 questions after the peer workload reported its exit. These timing partitions contain different questions.

The candidate includes 11.19 seconds of measured routing. Adding the 2.06-second one-time projection index build gives 45.22% wall-time saving.

Fallback output cost WAPE is 32.14% from the query and 23.55% after the original 256-token state and Q choice.

After the paid Q intervention, total-output WAPE is 23.10%. On the same 697 generations active at 128 answer tokens, remaining-output WAPE is 62.35% with the earlier estimate and 59.77% after the prefix update.

- [Registration](../research/stochastic_voc/mathqa-official-validation-replication-v1/REGISTRATION.json)
- [Actual timing and token audit](../outputs/stochastic-mathqa-official-validation-replication-v1-metal/AUDIT.json)
- [Regrading](../outputs/stochastic-mathqa-official-validation-replication-v1-metal/RECHECK.json)

## Observed outcome by route

| Route | States | Original70 correct | Candidate correct |
| --- | ---: | ---: | ---: |
| existing | 226 | 155 | 196 |
| expanded | 40 | 28 | 22 |
| projected | 42 | 32 | 28 |
| fallback | 592 | 397 | 402 |
| late_verify | 123 | 46 | 33 |
| option_at_cap | 1 | 0 | 0 |

The existing arithmetic route adds 41 correct answers. The remaining routes contribute a net loss of 18. Late VERIFY intervenes on 123 states and returns no legal option for 19. The full policy saves 145.38 further tokens per question relative to the reconstructed arithmetic-only control, with eight fewer correct answers across 1,024 paired states. The route breakdown is descriptive.

- [Route audit](../outputs/stochastic-mathqa-official-validation-replication-v1-metal/ROUTING_AUDIT.json)
