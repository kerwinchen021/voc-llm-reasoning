# Historical MATH-500 evaluation

Source: [`codex/zc-evaluation` at commit `3bbf846`](https://github.com/kerwinchen021/voc-llm-reasoning/tree/3bbf8461524b305e2704b491bb47c8bce9502bcd).
The archive copies selected IDs, per-question tables, method summaries, and
audits from that commit. Its original [evaluation guide](https://github.com/kerwinchen021/voc-llm-reasoning/blob/3bbf8461524b305e2704b491bb47c8bce9502bcd/docs/ZHUOWEI_EVALUATION.md)
and [replay inputs](https://github.com/kerwinchen021/voc-llm-reasoning/tree/3bbf8461524b305e2704b491bb47c8bce9502bcd/artifacts)
remain at the fixed source commit.

| Historical cohort | Frozen VoC | Fixed RESTART | Mean generated tokens, VoC / RESTART | Mean solver seconds, VoC / RESTART |
| --- | ---: | ---: | ---: | ---: |
| [Initial 50](initial50/methods.csv) | 61% | 61% | 1455.98 / 1470.73 | 37.22 / 37.57 |
| [Additional hard 50](hard50/methods.csv) | 46% | 47% | 1642.88 / 1663.93 | 37.96 / 38.26 |

The initial 50 used a random MATH-500 sample; the additional 50 were fresh
Level 4–5 questions. Both ran the **older GSM8K-trained four-action
controller**, Qwen3-0.6B, and the old action/budget configuration. Policy
accuracy averages two selected-action outcomes per question; fixed-budget
CoT used one answer per question. The two cohorts are disjoint, but the
hard-question follow-up was chosen after the initial study. These are
historical measurements, not v60 or VoC-S results.

The copied CSV/JSON tables support inspection and analysis. Full replay needs
the old branch's `voc_controller`, `voc_baseline`, archived raw inputs, and
`math-verify[antlr4_13_2]==0.9.0`; those dependencies are intentionally linked at the
fixed source commit rather than copied into this newer research branch.
