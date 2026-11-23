# Measured terminal-action selection on new MathQA prefixes

The study uses 123 unresolved prefixes from 512 independent MathQA questions. Two new draws per prefix and policy yield 1230 regraded paid branches. Every policy uses the same previously executed front path. The end-to-end comparison against Original70 is recorded in v68.

| Policy | Accuracy | Added seconds per question | Added tokens per question | Accuracy at matched time |
| --- | ---: | ---: | ---: | ---: |
| VERIFY | 66.70% | 0.0582 | 0.47 | 66.70% |
| RESTART | 65.33% | 0.0947 | 8.15 | 64.54% |
| Fixed 50/50 | 65.53% | 0.0794 | 4.37 | 64.93% |
| Greedy, fitted | 65.92% | 0.0873 | 5.34 | 65.04% |
| Softmax, fitted | 65.33% | 0.0789 | 4.44 | 64.79% |

Expected matching uses 0.0582 measured added seconds per question. Fixed VERIFY changes accuracy by +1.91 pp [+1.17, +2.69] relative to the fitted softmax. Softmax minus same-score greedy is -0.25 pp [-0.69, +0.19]. Softmax minus fixed 50/50 is -0.13 pp [-0.40, +0.08]. The mechanism audit compares states with RESTART probabilities near and farther from one-half.

## Earlier cap development

| Fixed candidate | Older 400 questions | Older 512 questions |
| --- | ---: | ---: |
| reference | 47.00% / +0.62 pp | 45.59% / +1.56 pp |
| verify_768_else_restart | 46.87% / +1.25 pp | 45.45% / +1.66 pp |
| verify_640_else_restart | 48.49% / +0.62 pp | 46.93% / +1.66 pp |

The cascade generates RESTART after a missing or non-option VERIFY answer and charges both generations. Reported savings and accuracy point changes are measured on earlier questions using archived prefixes paired with the newly acquired branches. Complete online execution is a separate comparison.

- [Measured action comparison](../outputs/stochastic-mathqa-validation-stochastic-rescues-v1-metal/AUDIT.json)
- [Mechanism audit](../outputs/stochastic-mathqa-validation-stochastic-rescues-v1-metal/MECHANISM_AUDIT.json)
- [Earlier cap comparison](../outputs/stochastic-mathqa-invalid-verify-cascade-v1-development/AUDIT.json)
