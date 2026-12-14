# Confirmatory sampling with a calibrated score window

Keep the original Q checkpoint and deterministic gate fixed. Calibrate candidate coverage on 192 archived development prefixes, before inspecting the new panel, with window 0.2079 and temperature 0.1465.

The fresh 64-question, two-seed Apple Metal panel has 9/128 states with two sampleable actions and 5/128 actual switches. In changed states there are 0 rescues and 0 harms.

| Policy | Accuracy | Complete generated tokens per question | Measured seconds per question |
| --- | ---: | ---: | ---: |
| Deterministic gate | 83.59% | 660.22 | 3.261 |
| Top-two sampling | 83.59% | 676.11 | 3.328 |
| Fixed STOP | 80.47% | 404.85 | 1.583 |

At 3.261 seconds, matched randomized minus deterministic is -0.12 points with interval [-0.32, +0.08].

The system-level accuracy and savings comparison against Original70 remains the independent v56 experiment.

- [Matched-time audit](../outputs/stochastic-action-gate-support-v1-metal/AUDIT.json)
- [Frozen support study](../research/stochastic_voc/action-gate-support-v1/REGISTRATION.json)
- [Original70 and short-path comparison](P13_ACTION_GATE.md)
