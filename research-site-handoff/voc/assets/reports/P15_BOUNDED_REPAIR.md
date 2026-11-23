# Bounded short-answer repair with frozen Qwen3

The experiment keeps the model and original Q checkpoint frozen. Decode the native prelude and stop at the first complete numeric box. Apply grounded arithmetic only when supported by the trace. If the text remains ungradable, append a short final-answer cue and budget 64 new tokens before independent RESTART.

## Development

| Policy | Accuracy (%) | Complete generated tokens |
| --- | ---: | ---: |
| original70 | 80.00 | 480.52 |
| v19 | 82.50 | 391.93 |
| early64-384 | 85.00 | 247.53 |
| early64-224 | 77.50 | 232.75 |
| early32-224 | 72.50 | 191.62 |

The frozen choice is early64-384. The confirmation cohort was held out before settings were locked.

## Held-out ASDiv

80 independent body groups, 2 seeds, 160 pairs on Apple Metal.

| Policy | Accuracy (%) | Complete generated tokens | Wall seconds per question |
| --- | ---: | ---: | ---: |
| Original70 | 73.75 | 582.98 | 2.994 |
| Short path v19 | 72.50 | 329.23 | 1.739 |
| Bounded repair | 71.25 | 263.93 | 1.163 |

Versus Original70, accuracy -2.50 pp [-8.75, +3.75] and output saving +54.73% [+49.32, +59.98]. Versus v19, accuracy -1.25 pp [-3.75, +1.88].

12 repairs attempted, 12 avoid a restart by yielding a gradable answer, and 5 are correct.

Advance full-output WAPE 24.93%. Stage-conditional estimates and exact token ledgers are stored with the audit.

Bounded independent retry is a development-only diagnostic on the 12 observed failure states. It succeeds 3/12 and 0/12 in its two draws and fails the predefined screen for prospective evaluation.

The existing SVAMP archive has no unexposed body group available for replication.

- [Primary audit](../outputs/stochastic-bounded-short-repair-v20-asdiv80-metal/AUDIT.json)
- [Stage cost and paired mechanism audit](../outputs/stochastic-bounded-short-repair-v20-asdiv80-metal/MECHANISMS.json)
- [Frozen development recipe](../research/stochastic_voc/bounded-short-repair-v20/FROZEN.json)
- [Bounded independent retry diagnostic](../outputs/stochastic-bounded-short-repair-v20-asdiv80-metal/short-retry-development/AUDIT.json)
