# Independent MathQA confirmation of expanded arithmetic coverage

448 previously untested questions, 896 paired states, and two new seeds. Original70 outcomes are shared between policies for unchanged execution paths.

| Policy | Accuracy | Generated tokens per question |
| --- | ---: | ---: |
| Original70 | 64.62% | 921.05 |
| Prior program rule | 67.52% | 737.63 |
| Expanded program rule | 67.52% | 703.45 |

The expanded rule changes accuracy by +2.90 points [+0.90, +5.03]. By seed +3.12, +2.68 points. Generated-token savings are 23.63%. The partitioned schedule saves 21.42% of measured component time, including routing; index setup takes 3.26 seconds and is reported separately. The measured local schedule includes a period of shared Apple GPU use.

For 337 fallback questions the query ridge model has 48.29% WAPE. The prefix and frozen Q estimates give 44.75%. Stage-wise median forecasting gives 36.84% WAPE and -26.26% aggregate bias.

- [Registered protocol](../research/stochastic_voc/mathqa-program-expansion-confirm-v1/REGISTRATION.json)
- [Confirmation audit](../outputs/stochastic-mathqa-program-expansion-confirm-v1-metal/AUDIT.json)
- [Independent regrading](../outputs/stochastic-mathqa-program-expansion-confirm-v1-metal/RECHECK.json)
- [Cost addendum audit](../outputs/stochastic-mathqa-program-expansion-confirm-v1-metal/ROBUST_COST_AUDIT.json)
