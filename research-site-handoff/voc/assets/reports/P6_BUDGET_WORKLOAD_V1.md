# Output-token economics on the five-budget development panel

One Qwen3-0.6B model, 32 reused development questions and two saved draws per
action. The analysis reconstructs 3,465 policy arrays, including each fit's
four fixed-action controls. Every accuracy and output count matches the saved
results. Complete input tokens, model calls and verifier calls are included in
the table. A linear program independently checks the fixed-action mixture
frontier over the same empirical accuracy floors.

| Policy or retrospective reference | Observed accuracy | Output / question | Submitted input / question | Model calls / question |
| --- | ---: | ---: | ---: | ---: |
| Original70 greedy at B4608 | 70.3125% | 608.59 | 718.39 | 2.281 |
| B4608 fixed STOP | 71.8750% | 471.39 | 461.69 | 2.000 |
| Frozen B4000/D24 reference-c2 mode, mean across fits | 72.9167% | 546.66 | 613.28 | 2.188 |
| Fixed-action mixture at that observed accuracy | 72.9167% | 520.29 | 548.69 | 2.111 |

The last row uses B4608 STOP with weight 8/9 and B4000 CONTINUE with weight
1/9. Its weights were calibrated on these development means. At matched
observed accuracy, the learned three-fit mean adds 26.37 outputs and 64.59
submitted inputs per question. Comparing each fit at its own accuracy, the
additional outputs are +4.07, -24.51 and +99.55 for seeds 42, 43 and 44.
The setup ledger for each D24 fit attributes 218,971 generated tokens, 301,665
submitted inputs, 692 model calls and 38 verifier calls to the 24 training
and 32 validation questions. The fitting and auxiliary analysis wall time was
about 3.3 local CPU seconds per fit. The separately recorded physical v6
acquisition uses at least 2,315,067 outputs and 3,345,745 submitted inputs.

Against sunk original70 setup, the three conditional output-token crossings
are approximately 3,663, 2,478 and 5,815 questions. Against the fixed-action
mixture at each fit's accuracy, only seed 43 has a favorable per-query slope.
On this panel it would recover its attributed acquisition outputs near 8,934
questions. These are workload projections based on generated tokens and
retrospective accuracy. Population accuracy, complete setup cost, hardware
time and generalization determine whether an actual crossing exists.

At the original accuracy plus 0.1 percentage points, the 20 fixed controls
reach the empirical floor at 466.15 output tokens through mixing. The best
individual saved policy reaches it at 471.39. Even granting freely available
controllers and arbitrary global mixtures, the minimum is 466.11, equivalent
to a 23.41% saving. This falls short of 426.02 and 365.16 tokens required for
30% and 40% savings. An outcome-informed action distribution at B4000 also
needs 466.11 outputs at this floor in the two-draw table. At B4608 the minimum
is 471.39. The cross-repeat outcomes vary substantially. For B4000 the two
held-repeat evaluations give 78.125% and 62.5%, using the same questions.
These bounds apply to this empirical table and the tested action menu.

A secondary control for the frozen 48-question study now fixes the 8/9 and
1/9 weights before any online outcomes. Its expected accuracy and cost use
the already registered fixed-action records. The study still uses 24 actual
policy configurations and existing checkpoints. This comparison is especially
important because a gain over original greedy can disappear against fixed
controls with comparable quality. Reserved confirmation remains sealed.

Reproduce with `python -m stochastic_voc.budget_workload_diagnostic`,
`python -m stochastic_voc.budget_workload_bounds` and
`python -m stochastic_voc.budget_workload_figure`. Run the diagnostic in a
fresh output location to preserve the delivered results. Data provenance and
complete results are under `artifacts/stochastic-budget-workload-v1`.
