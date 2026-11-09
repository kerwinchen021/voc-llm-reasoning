# Development accuracy–cost analysis

Local analysis on 2026-11-08 (America/New_York), using the immutable collection
in `../long20-v2-20261109/collection/`. No new GPU calls or LLM training.

- `report.json`: strict input hashes, all-20-question action replay, full costs,
  fixed-policy random-mixture frontier, paired question-bootstrap intervals,
  nine lambda fits, separate 7-question calibration replay, token amortization.
- `fixed_policies.csv`: full-20-question descriptive fixed-policy costs/scores.
- `model-penalty-*.json`: CPU-fitted models with original collection provenance.
- `frontier.png` / `frontier.pdf`: standalone descriptive plots.
- `sha256.json`: checksums of files in this archive, excluding itself.

**Not independent test evidence.** No dollar-cost or equal-quality amortization
claim has been established. Generated tokens are a cost proxy; tool costs,
input tokens and CPU controller dispatch times are reported separately.
The reused calibration cohort and all-20-question cohort must not be compared
as if they were the same population. Sampled oracle values are optimistic.

See [the research plan](../../docs/TRADEOFF_RESEARCH_PLAN.md) for results,
limitations, experiment gates, related work and exact reproduction commands.
