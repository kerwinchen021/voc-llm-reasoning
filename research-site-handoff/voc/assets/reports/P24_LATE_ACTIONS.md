# Late VERIFY and RESTART with a complete policy budget

448 matched question groups and 896 states from the deployed arithmetic comparison. We execute both late alternatives for 69 states. Original and arithmetic aggregates were already open. The rule is selected using the preceding 400 and 512 questions.

| Policy | Accuracy | Accuracy difference | Generated tokens per question | Savings |
| --- | ---: | ---: | ---: | ---: |
| Original70 | 64.62% | — | 921.05 | — |
| Arithmetic route | 67.52% | +2.90 pp | 703.45 | 23.63% |
| Late VERIFY | 66.07% | +1.45 pp | 592.06 | 35.72% |
| Late RESTART | 67.41% | +2.79 pp | 596.98 | 35.18% |

The prespecified VERIFY contrast has a paired accuracy interval of [-0.89, +3.79] points. Both seed point effects exceed the baseline. RESTART is a recorded secondary control with a paired interval of [+0.33, +5.25] points. Its observed accuracy is higher at a small increase in output tokens.

We measure the added branches themselves. The original native suffix has an archived generated-token count. Full equivalent latency is a distinct measurement in the repeated-seed run.

- [Selection record](../research/stochastic_voc/mathqa-program-expansion-confirm-v1/FULL_POLICY_LATE_ADDENDUM.json)
- [Measured outputs](../outputs/stochastic-mathqa-full-late-policy-v1-metal/AUDIT.json)
