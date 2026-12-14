# Reasoning and answer budget reallocation on a larger panel

The 128-question two-seed continuation screen selects immediate finalization. The forced numeric output screen evaluates native caps of 128, 192 and 256. A concise pre-solve prompt then permits the model to complete a short derivation. We screen 64- and 128-token variants and question-conditioned routing on the same development groups.

The selected policy is a question-conditioned router. Development yields 72.27% at 247.11 generated tokens.

The independent confirmation panel contains 192 body groups and 384 states. Each block uses both seeds with no outcome-based retuning.

| Policy | Accuracy | Complete generated tokens | Measured seconds per question |
| --- | ---: | ---: | ---: |
| Original70 | 76.82% | 501.87 | 2.886 |
| Fixed short path (v58) | 75.78% | 251.69 | 1.338 |
| Selected concise policy | 75.00% | 241.88 | 1.477 |

Compared with Original70, accuracy changes by -1.82 points [-6.51, +3.91], saving 51.80% output [+49.64, +53.76]. Compared with v58, accuracy changes by -0.78 points [-3.12, +1.30]. The fixed v58 short path changes accuracy by -1.04 points [-5.99, +4.43] against Original70 and saves 49.85% output. Advance token WAPE is 24.46%.

- [Held-out audit](../outputs/stochastic-concise-routing-v23-asdiv192-metal/AUDIT.json)
- [Paired sensitivity](../outputs/stochastic-concise-routing-v23-asdiv192-metal/PAIRED_EFFECTS.json)
- [Prospective recipe](../research/stochastic_voc/concise-routing-v23/FROZEN.json)
- [Continuation development](../research/stochastic_voc/continuation-gate-v21/DEVELOPMENT.json)
- [Forced numeric development](../outputs/stochastic-compact-output-v22-development-metal/AUDIT.json)
- [Concise development](../outputs/stochastic-concise-routing-v23-development-metal/AUDIT.json)
