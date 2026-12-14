# Baselines

Keep the proposal's three comparison classes:

1. Fixed-budget chain-of-thought. Implemented in `voc_baseline/` with
   executable configurations. Offline tests pass; real-model validation is
   pending. Budgets are upper limits, not forced minimum response lengths.
2. Confidence-based early stopping. Define the confidence signal and tune
   thresholds on validation problems only. Not implemented.
3. Budget-matched metacognitive control. Document the selected method,
   resource budget, available actions, tools, and any deviations from its source.
   Not implemented.

Compare against the same frozen base model and use shared prompting,
answer finalization, scoring, and cost accounting where applicable.
Document differences in action availability; do not attribute extra tool
capabilities to better learning alone.

A simplified method inspired by CoT2-Meta is not a full reproduction of
CoT2-Meta. No external baseline code has been copied into this scaffold.
