# P5 — Decision-focused counterfactual allocation

Completed masked-pool development replay; no prospective GPU savings or independent confirmation.

15 method/seed runs; 60 budget checkpoints; 120 greedy/fixed-Softmax metrics independently recomputed. Revealed rollouts, inputs, generated tokens, calls, cost forecasts and all controller checkpoint hashes verified. Initial Q coefficients match exactly across methods within each seed.

| Method, at largest acquisition cap | Accuracy (%) | Full inference tokens | Revealed training tokens | Local fit seconds |
|---|---:|---:|---:|---:|
| uniform | 73.83 | 656.21 | 1,512,380 | 85.46 |
| random | 73.44 | 670.50 | 1,512,940 | 85.38 |
| max_uncertainty | 73.57 | 634.91 | 1,512,670 | 77.78 |
| smallest_margin | 73.57 | 660.20 | 1,512,733 | 85.08 |
| decision_focused | 74.09 | 661.73 | 1,512,406 | 82.43 |

The decision-focused heuristic changes accuracy by +0.2604 percentage points versus uniform, with problem-bootstrap 95% interval [-0.6510, +1.1719]. It adds 5.5130 full inference tokens, interval [-20.8204, +31.3283]. Both contrasts are inconclusive. At twice the initialization budget it matches mean observed accuracy and saves 1.26% inference tokens, with saving interval [-2.18%, +4.73%]; this is not noninferiority or an efficiency win. All five final greedy results remain below the frozen original70 baseline (75.39%, 612.24 tokens) on the same development cohort.

Priorities are a Gaussian top-two regret-reduction proxy divided by observed bundle cost. Raw head disagreement is not a calibrated posterior. Within a batch the priority scores remain frozen; costs and available repeats update after each reveal. This stage does not address on-policy state visitation or multi-decision continuation shift.

The pool was already fully acquired. The replay reuses it with sequential masks, reserves worst-case executable cost before each reveal, and refits after at most64 bundles. GPU collection wall time cannot be reconstructed by summing per-row batch-context timings.

## Additional observed-menu headroom diagnostic

The empirical minimum cost ignoring accuracy is 458.25 full tokens. Matching the original70 accuracy with outcome-aware per-state LP allocation gives 483.48 tokens (21.03% saving). Raising accuracy by0.1pp gives484.50 (20.86% saving). These are optimistic bounds on observed four-draw means, not bounds on population expectations or deployable methods.

All six two-repeat-selection/two-repeat-evaluation splits lose accuracy (-1.61 to -4.59 pp) despite fitting the selection-side quality constraint. Same-state repeat transfer exposes noisy selection; no independent-problem result is claimed.

Follow-up: nested v4 calibration and frozen-Q v5 selection both completed and failed the gate. The 80-question confirmation cohort stays sealed. The next registered diagnostic varies actual decoding budgets; it is not yet a result. See the v44 manuscript and artifacts/stochastic-development-v44/.
