# Training-CV total loss and historical explanatory assets

Current experimental presentation uses the [original held-out study](../../gain-study-20261109/measured-loss-views/).
This directory contains200-question training CV; its historical synthetic assets
are excluded from experimental result displays. The generator defaults to measured
points only; `--include-concept` is explicit opt-in for historical reproduction.

- `observed-total-loss-zh.{png,pdf,svg}`: all ten measured development candidates;
  one fixed evaluation weightα=.1, copied from the registered primary price.
  The lowest observed mean is fixedContinue. Lines only guide reading across
  different policies; the Restart upturn is not a within-policy budget effect.
- `observed-total-loss.{json,csv}`: exact real candidate means, error/cost
  components, source/audit hashes and the fixed evaluation weight.
- `u-shape-concept-zh.{png,pdf,svg}` and `concept-only.json`: explicitly
  **synthetic, not experimental** functions for explaining the U-shaped objective.
  The star is an analytic optimum of that example, not a measured token budget.

Neither view is a new endpoint, independent test or model-superiority claim.
All original frontiers, failed gates and reserved test questions remain intact.
No GPU was started. [Full explanation](../../../docs/TOTAL_LOSS_VISUALIZATION.md).
