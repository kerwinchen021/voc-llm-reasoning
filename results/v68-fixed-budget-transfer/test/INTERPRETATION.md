# Where the eight additional correct answers came from

Frozen v68 solved 84 of 200 attempts on the 100-question MATH-500 test. The development-selected fixed cap solved 76. Mean generated tokens were 389.75 for v68 and 398.86 for the fixed baseline. The paired accuracy difference was +4.0 percentage points (95% question-bootstrap interval, −1.0 to +9.0). Mean end-to-end time was 9.60 s for v68 and 9.42 s for the fixed cap. [Primary test results](RESULTS.md)

## What happened on the same question and seed?

The baseline had an answer-stage limit of 384 tokens. The controller could stop actively, finish naturally, or reach its 512-token limit. The table groups all 200 pairs by the outcome of the **v68** run. A win means only v68 was correct, and a loss means only the fixed baseline was correct. Token differences include thinking, answer and final-readout generation, summed across the pairs in each row.

| How the v68 answer ended | Pairs | v68 correct | Fixed correct | Wins | Losses | Net correct | Extra tokens used by v68 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Controller chose STOP | 46 | 5 | 10 | 1 | 6 | −5 | −10,013 |
| Model finished naturally | 103 | 74 | 62 | 12 | 0 | +12 | +1,636 |
| Model reached the 512-token answer limit | 51 | 5 | 4 | 2 | 1 | +1 | +6,557 |
| **All attempts** | **200** | **84** | **76** | **15** | **7** | **+8** | **−1,820** |

All 12 wins in the natural-finish group occurred among the 29 attempts where the v68 answer ran past 384 tokens. On those 29 attempts v68 was correct 19 times and the fixed cap 7 times. On the other 74 natural finishes the two methods agreed on correctness and used the same number of generated tokens in each pair. Five of the 46 active stops happened after token 384.

On this sample, the active-stop group supplied the token savings and had five fewer correct answers. The natural-finish and cap groups together had 13 more correct answers. Group membership depends on the path v68 took. These counts describe where the aggregate difference arose. The independent contribution of the learned stopping rule would require a comparison with a policy that also allows long answers and selects different points to stop at a similar average cost.

## Reading the two evaluations together

![Accuracy versus mean generated tokens, shown separately for the earlier 50 questions and the independent 100 questions](accuracy-cost.png)

The earlier 50-question evaluation compared six policies. Against a run with early exit disabled at the same 512-token maximum, token-first v68 saved 14.24% of generated tokens, with an accuracy difference of −2.0 percentage points (95% interval, −6.0 to +2.0). The fresh 100-question evaluation asked whether v68 could beat a fixed cap selected for similar *average* token use. Each comparison uses the questions in its own panel. [50-question results](../../v68-math500-20261203/holdout/RESULTS.md) · [100-question results](RESULTS.md)

The action breakdown is a post-hoc description. To reproduce the counts, pair the scores by `problem_id` and `seed`, attach the v68 run's `action` and `answer_tokens`, then sum the two correctness indicators and generated-token differences within each action. [Per-attempt scores](report/per_attempt.csv) · [Restore the run records](../../../evaluation/zhuowei/paper_baselines/REPRODUCE.md) · [Original protocol](../PROTOCOL.md)
