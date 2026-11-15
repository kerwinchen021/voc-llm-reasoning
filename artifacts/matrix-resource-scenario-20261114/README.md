# Multi-backbone resource scenario

Updated 2026-11-15 01:43 UTC (2026-11-14 20:43 EST).

This is planning, not a new run or a performance claim. It uses recorded
Qwen3-0.6B acquisition times on the RTX 3090 at $0.2085926/hour including storage.
The scenario covers three backbones, two task families and three sampling seeds,
with 512 training, 128 validation and 1,152 evaluation questions per task.

| Scenario | GPU hours | Compute plus storage |
| --- | ---: | ---: |
| Reuse each model/task fit across three evaluation seeds | 103.38 | $21.56 |
| Independent training and validation for each seed | 144.19 | $30.08 |

Both assume every backbone and task is as fast per question as the measured small
model. This is optimistic, not a guaranteed lower bound or a new provider quote.
It excludes larger-model slowdown, longer answers, LYNX, independently trained
checkpoint comparisons, deployment-latency measurements, setup, network and
retries. Actual costs may be substantially higher.

The sample-size calculation is exploratory: 1,152 rounds up a pilot-based normal
approximation of 1,056 independent questions at a proposed two-percentage-point
noninferiority margin. Neither the margin nor final design is registered. Multiple
seeds share question clusters; they do not multiply the independent sample size.
The second task's question availability and exposure registry must be checked.

The current controller fails the additional training-only signal checks, so a
large confirmation sweep should follow a stronger development result. The next
protocol needs constant-gain/cost controls, separately frozen validation choices,
fresh confirmation questions and honest negative-result preservation.

`ESTIMATE.json` gives the component calculations, assumptions and input hash.
