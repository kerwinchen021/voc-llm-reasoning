# Five actual budgets: completed evidence and interpretation

Updated 2026-11-18 after both audits. One frozen Qwen3-0.6B, 96 training and 32 reused development questions, 256-token prefixes, original four-action executor and terminal utility. There are 4,220 selected action trajectories, two draws per feasible action. Reserved80 remains unopened.

## Complete findings

All 45 Q configurations and their five-fold reliability models completed. Policy probabilities, grades, feasibility and token accounting passed reconstruction. 23 budget/size/recipe combinations clear the prespecified within-Q development gate. Four are stochastic reference policies, all at B640/D24, where accuracy is very poor. The others are deterministic modes or fixed controls. At D96 none passes in the primary fits. The separately registered 15-configuration supplement with disjoint bootstrap streams also passed audit, but no D96 recipe clears the gate in both groups. This does not evaluate stability of D24/D48 candidates.

| Same 32-question comparison | Accuracy | Full output tokens | Saving versus original Q |
|---|---:|---:|---:|
| Original70 greedy, B4608 | 70.3125% | 608.59375 | — |
| Always STOP, B4608 | 71.8750% | 471.390625 | 22.5443% |
| Reference-c2 deterministic mode, B4000/D24, three-fit mean | 72.9167% | 546.661458 | 10.1763% |

The last row is an eligible development candidate. Versus its own B4000/D24 greedy, it gives +1.0417 pp and 19.2058% fewer outputs; the pointwise problem-bootstrap accuracy interval is [−3.6458,+5.7292] pp. Versus original70/B4608, its +2.6042 pp estimate has interval [−9.8958,+15.6250] pp. Cross-budget intervals pair questions, not continuation seeds. STOP/B4608 gives +1.5625 pp versus original70, interval [−6.25,+10.9375]. None establishes population noninferiority or an actual deployment latency improvement.

## Cost prediction and termination

At D96, expected full-token WAPE is approximately 5.16%, 10.61%, 9.63%, 10.47%, 11.79% for B640/1000/2000/4000/4608. A restrictive cap can make cost prediction easier without improving decisions. B640 leaves only 128 answer tokens: STOP accuracy is 20.3125%, and 79.6875% of answers reach the cap and fail the unchanged parser. The larger-budget accuracy–cost cloud must remain visible beside these cheap points. This is not preservation of high accuracy at low cost.

## Excluded-budget prediction

Recommendations at B1000/B4000 were sealed before scoring their policy grids. Mean utility regret to the observed fixed-Softmax optimum is 0.02327088 for greedy and the fitted constant, 0.01633650 for the size/budget rule, and 0.00169592 after adding training-only OOF advantage RMSE. This is a favorable configuration-transfer signal on the primary grid, not a scaling law. The comparator optimum uses two noisy draws, all configurations share 32 reused questions, and seeds42/43/44 overlap bootstrap streams.

The disjoint-seed supplement has D96 only. Its reliability and size/budget rules both have regret 0.01830619, versus fixed-c0.01249773 and greedy0.03669675. It omits D24/D48 from rule fitting, so comparison with the full primary grid confounds fitting support and seeds. Do not call it a pure seed replication or promote its winners. A frozen recipe on fresh development questions remains necessary.

## Mechanism

At D96/B2000, reference c2 has predicted-value sacrifice 0.064834 and relative-error correction 0.092967: net utility +0.028133, pointwise95% interval [−0.011042,+0.074949]. At B1000/B4000/B4608 its net means are negative. The sign varies with budget, but no reliably positive regime is isolated. Utility gain also does not establish matched-accuracy token savings. Deterministic modes, fixed actions and development-fitted mixtures remain necessary controls. The four stochastic B640/D24 gate passes are not a high-accuracy success.

## Physical cost and recovery

The initial bounded run completed four budgets and 92 whole B4000 question groups, then hit its two-hour deadline. A separately registered recovery regenerated36 whole groups and all their actions/repeats. The interruption, partial93rd question and both receipts remain immutable.

Selected analysis corpus:2,314,690 outputs, 3,345,322 submitted inputs, 7,800 calls. Recorded physical acquisition across both runs: at least2,315,067 outputs, 3,345,745 inputs, 7,802 calls. Interrupted in-flight work can be absent, so physical totals are lower bounds. Recorded completed-batch wall time is 7,494.93 seconds, excluding unrecorded interrupted work. Own-slot time is 7,243.79+574.35 seconds. Quote-times-slot estimates are$0.55446+$0.04396=$0.59843, not an invoice. Primary fitting/analysis used428.61 CPU wall seconds and supplementary fitting/analysis219.17 seconds; later diagnostics/plotting add overhead. These are not per-policy online latency.

BOSS produced no model results. Attempt1 failed before loading because its package omitted a transitive controller dependency; the repaired isolated-import package passed locally, but attempt2 remained Scheduling without SSH. It was stopped and actual Inactive verified before the unchanged deadline. Failures and separate resource records are retained; no external performance reproduction is claimed.

## Next decision

No publication-level claim is established. Preserve the original Q architecture and frozen reasoner. Freeze the deterministic candidate, stochastic counterpart and strong controls before fresh development/online comparison; count full outputs, inputs, controller/verifier work and measured inference time. Keep reserved80 sealed. Broader observation-depth coverage remains a separately specified alternative if the candidate fails. Do not silently change terminal Q targets or run another unrestricted temperature search.

Evidence: `artifacts/stochastic-budget-v6/`, `artifacts/stochastic-budget-seed-stability-v1/`, original and recovery archives, protocols and source packages. Presentation-only figures are in `artifacts/stochastic-budget-v6-presentation/`; original figures and scientific outputs are preserved.
