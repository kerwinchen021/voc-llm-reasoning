# What our baselines mean, and what has actually been compared

2026-11-13. Both A64 and the frozen B64 replication are complete/audited; the favorable A64 frontier region did not repeat. Dense Stop subsequently measures35 settings; its preselected token primary loses two correct answers, while an exploratory joint0.12 point matches48/64 and saves21.08% tokens/20.16% time against Fixed512. That selected point completes a frozen64-question,19-configuration confirmation with all15 original controls:51/64 versusFixed51252/64, and33.35% moreGPU dollars. The token0.04 fixed secondary reaches54/64 with8.49% fewer tokens, but6.81% moreGPU dollars; its accuracy interval includes zero. It is not a prior-paper reproduction. Earlier studies stay separately labeled.

## Fixed512

Fixed512 is an inference policy on the **same** pinned Qwen3-0.6B solver, not
a different pretrained model. Our registered protocol first generates up to256
reasoning tokens, then permits up to512 more reasoning tokens before finalizing
with the common4096-token answer cap. Natural stopping can shorten either
generation. Full generated tokens include checkpoint, continuation and answer;
the entire request is not limited to512 tokens. Prefix generation, finalization,
tools and controller overhead are included in measured resources.

The latest B64 primary and Fixed512 both answer48/64, while Advantage uses9.17%
more tokens,45.80% more GPU dollars and9.89% more time. Price0.2 answers43/64,
saves24.71% tokens/23.72% time and only1.90% dollars; the last interval includes
zero. See the [B64 report](ADVANTAGE_REPLICATION_RESULTS.md).
The earlier A64 primary answers50/64 versus47/64 but costs67.38% more; its price0.2
answers49/64 and saves30.26% tokens/10.04% dollars/29.22% time. These direct
contrasts differ from the complete14-control envelope. Both cohorts and all
unfavorable points remain in the [A64/B64 comparison](../artifacts/advantage-comparison-20261112/three-experiment-comparison.md).
Neither establishes superiority to the proposal papers. See the [A64 report](ADVANTAGE_VOC_RESULTS.md).
The older128-question LoRA endpoint is separately retained in [its report](LORA_VOC_CONFIRMATION_RESULTS.md).

## Current evidence

| Comparator | Measured status | Interpretation |
| --- | --- | --- |
| Fixed-budget policies | Complete on the same questions, multiple budgets | Basic compute-control references, not named prior-paper methods |
| Fixed Verify/Restart policies | Latest A64 includes FixedVerify512; fixed Restart appears in earlier suites | Action controls; retain favorable and unfavorable comparisons |
| Matched-new-head confidence stopping | Three thresholds measured in both A64/B64 alongside three frozen thresholds | Share new fitting data/STOP head; isolate action allocation from better confidence estimation |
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

后续STOP收益LoRA只增加一次896题训练和256题OOF开发重放；不是新独立服务对比，也不是上述论文复现。同token相对完整312点开发对照−3.002pp，未通过门槛。所有旧A64/B64测量仍保留；详情和新图见[STOP_GAIN_LORA_RESULTS](STOP_GAIN_LORA_RESULTS.md)。
