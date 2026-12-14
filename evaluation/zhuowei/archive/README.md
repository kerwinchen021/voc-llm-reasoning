# Historical MATH-500 evaluation

[Run the archived controller tests and replays](legacy/README.md) · [Initial results](legacy/docs/ZHUOWEI_MATH50_RESULTS.md) · [Hard follow-up](legacy/artifacts/zc-math-hard50/README.md) · [Supervision ablation](legacy/docs/ZHUOWEI_COUNTERFACTUAL_ABLATION.md)

The tables below summarize Zhuowei Chen's earlier experiments. The [legacy directory](legacy/) contains the original controller, grader, test cases and replay inputs from [commit 3bbf846](https://github.com/kerwinchen021/voc-llm-reasoning/tree/3bbf8461524b305e2704b491bb47c8bce9502bcd). It runs separately from the [current evaluation](../README.md).

| Historical cohort | Frozen VoC | Fixed RESTART | Mean generated tokens, VoC / RESTART | Mean solver seconds, VoC / RESTART |
| --- | ---: | ---: | ---: | ---: |
| [Initial 50](initial50/methods.csv) | 61% | 61% | 1455.98 / 1470.73 | 37.22 / 37.57 |
| [Additional hard 50](hard50/methods.csv) | 46% | 47% | 1642.88 / 1663.93 | 37.96 / 38.26 |

The initial 50 used a random MATH-500 sample; the additional 50 were fresh
Level 4–5 questions. Both ran the **older GSM8K-trained four-action
controller**, Qwen3-0.6B, and the old action/budget configuration. Policy
accuracy averages two selected-action outcomes per question; fixed-budget
CoT used one answer per question. The two cohorts are disjoint, but the
hard-question follow-up was chosen after the initial study. See the [current MATH-500 results](../../../results/README.md) for the v68 studies.
