# What our baselines mean, and what has actually been compared

2026-11-11. This is a comparison-status record, not a new experimental result.

## Fixed512

Fixed512 is an inference policy on the **same** pinned Qwen3-0.6B solver, not
a different pretrained model. Our registered protocol first generates up to256
reasoning tokens, then permits up to512 more reasoning tokens before finalizing
with the common4096-token answer cap. Natural stopping can shorten either
generation. Full generated tokens include checkpoint, continuation and answer;
the entire request is not limited to512 tokens. Prefix generation, finalization,
tools and controller overhead are included in measured resources.

The latest fresh128-question primary comparison was Fixed51292/128 versus LoRA
VoC95/128:2.34pp higher observed accuracy,2.75% lower GPU-only deployment cost and
14.23% lower mean time. Accuracy/dollar intervals include zero. This says nothing
yet about beating either proposal paper. Full data and limitations are in
[the final LoRA report](LORA_VOC_CONFIRMATION_RESULTS.md).

## Current evidence

| Comparator | Measured status | Interpretation |
| --- | --- | --- |
| Fixed-budget policies | Complete on the same questions, multiple budgets | Basic compute-control references, not named prior-paper methods |
| Fixed Verify/Restart policies | Present in earlier v2 suite; not both in latest LoRA suite | Action controls; retain favorable and unfavorable comparisons |
| Old VoC variants | Complete in their registered suites | Internal version comparisons, not external state of the art |
| Accuracy-only/token-only controls | Complete where registered | Objective ablations, not a reproduction of a paper |
| Knowing When to Quit | **No faithful implementation/measurement completed here** | Its selective-abstention metrics are different from always returning an answer |
| CoT²-Meta | **No faithful implementation/measurement completed here** | A budgeted metacognitive method; Fixed512 is not its substitute |

## What the papers actually address

[Knowing When to Quit](https://proceedings.mlr.press/v306/davidov26a.html) treats
mid-generation abstention as an explicit action, with an abstention reward
governing a compute/information tradeoff. Its authors provide
[reproduction code](https://github.com/HenDav/mid-gen-abs), including a tokenwise
value head and selective evaluation. Our STOP action instead finalizes an answer.
Abstention cannot be relabeled as successful answer generation. An adapted
comparison must report both all-question accuracy and selective accuracy/coverage,
and charge any fallback computation.

[CoT²-Meta](https://arxiv.org/html/2603.28135v1) optimizes answer utility under a
finite inference budget. Its tree controller expands, prunes, repairs, stops and
may invoke fallback. Generation, process evaluation and control-side queries all
count toward its budget. It already addresses compute allocation; describing
prior work as considering accuracy alone would misstate the comparison. Its
published backbone/settings differ from our small-model setup.

Our proposed distinction is **action-specific paired counterfactual learning
combined with physical batch GPU-cost and latency control**. Whether that
distinction produces a better frontier remains an empirical question.

## Fair next comparison

Use the same solver revision, data, hardware, answer grading and workload for
all controllers. Keep published-paper results separate from adaptations to our
Qwen3-0.6B. Pin source/configurations and label deviations before generating test
answers. A single-checkpoint probability threshold is a checkpoint adaptation,
not a tokenwise reproduction of Knowing When to Quit. A generic verify/restart
heuristic is not a faithful CoT²-Meta implementation.

Charge input/output tokens, oracle queries, tool work, feature forwards, planning,
queueing and full allocated GPU time. If the scheduler changes, run every
baseline on that scheduler too. Include the strongest measured baseline envelope
and simple Verify, rather than reporting only a weak Fixed512 reference.

The final three experiments are: minimum money/time at matched accuracy; maximum
accuracy under a dollar or time cap; and attainable accuracy under both caps.
Report paired uncertainty and infeasibility, with independent test questions and
no selection using test answers. A mixed-policy envelope is an estimate from
actual policy measurements, not a new measured controller. The full original
paper/backbone replication is not covered by a small batch-cost pilot budget.
