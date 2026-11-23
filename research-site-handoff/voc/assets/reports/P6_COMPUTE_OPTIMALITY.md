# P6: no verified training–inference break-even yet

The five-budget study has completed. Its [workload accounting](P6_BUDGET_WORKLOAD_V1.md)
reconstructs 3,465 policy arrays. At the frozen candidate's 72.92% development
accuracy, a fixed-action mixture uses 520.29 outputs instead of 546.66.
Only one of the three fits has a favorable output-token slope at matched
observed accuracy. A secondary test of the frozen mixture will use the
48-question online panel. The historical analysis below still records why
a hardware-level or independently verified break-even remains unsupported.

The compute-optimality claim remains unsupported. A valid comparison needs an accuracy-feasible pair, measured training/acquisition and inference costs in compatible units, and uncertainty for the workload crossing. Neither a token count alone nor the algebraic total-cost equation establishes that result.

## Current feasible-comparison problem

On the reused 64-question development set, original70 greedy obtains 75.3906% at 612.2422 full output tokens. The v3 and v4 selections meet or exceed that accuracy point estimate but use 818.4854 and 748.3631 tokens, respectively, while requiring additional estimation/selection work. They offer no positive token-saving denominator for a break-even calculation against this reference. The v5 selection uses 583.7617 tokens but drops to 75.0%; it fails the corresponding accuracy point-estimate constraint. The v7 procedure retains greedy. These are development comparisons, not population accuracy guarantees.

## What is measured and what is missing

| Component | Recorded evidence | Remaining limitation |
|---|---|---|
| Original controller acquisition | 707,278 generated tokens; 3,307.69 seconds batch collection time | Historical fitting and full selector-search cost are incomplete. |
| Expanded v3 acquisition | 2,298,228 generated tokens; 4,159.53 seconds batch collection time | All-action research acquisition is not selected-policy online latency. |
| v3 local fitting/search | 294.33 CPU seconds | CPU seconds and GPU seconds cannot be added as equivalent compute without an explicit conversion. |
| Frozen-phase online inference | Actual prefix/action/controller timing components and complete output/input counts | Shared forks are not independently timed service requests; primary policy does not save compute. |
| Offline active-allocation replay | All revealed training costs and local fit costs retained | Entire outcome pool had already been acquired; no prospective GPU savings. |
| Five actual budgets v6 | Running under a fixed two-hour acquisition limit | Complete results, accuracy feasibility and online speedup are not yet established. |

For two accuracy-feasible systems, let incremental training cost be ΔC_train and positive per-query saving be S_infer. A positive crossing M=ΔC_train/S_infer is meaningful only when these quantities are measured in the same cost convention and S_infer>0. If inference cost increases, or accuracy feasibility fails, report no supported crossing rather than forcing a positive workload.

Future figures should show the measured training-plus-M-inference frontier over predefined accuracy targets, compare maximum training with simple defaults, and test workload recommendations on excluded configurations. Original costs must be charged consistently to all policies that depend on them. Token-equivalent projections, quoted-dollar estimates, batch times and actual service latency must remain distinct. No economic claim advances from the current data.
