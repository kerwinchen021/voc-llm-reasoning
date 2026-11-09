# Frozen-policy test study

30 new GSM8K test questions, Qwen3-0.6B FP16, 196 paired action rollouts.
See [the full results and limitations](../../docs/TRADEOFF_TEST30_RESULTS.md).

- `sealed_registry.json`: model/choice hashes pushed in `fc4d026` before viewing any test scores. The supplementary policy uses offline outcome-table replay.
- `raw/`: unchanged cloud-generated manifests, states, outcomes, errors and original summary. Original numeric grading is retained, including formatting false negatives.
- `analysis/policy_summary.json`: corrected shared-overhead postprocessing, with source fingerprint. Raw generation and choices unchanged.
- `analysis/statistical_summary.json`: all fixed and frozen policies, paired question uncertainty, same-budget mixture comparison and training-investment effect.
- `analysis/tradeoff.*`, `analysis/training_investment.*`: real PNG/PDF/SVG plots, original strict grading explicitly labeled.
- `analysis/numeric_format_sensitivity.json`: **post-hoc** uniform format audit using the pinned official gold dataset. Includes all changed rows, wrong answers that remain wrong, and same-budget uncertainty. Does not replace primary scores.
- `analysis/saved_value_diagnostics.json`: post-hoc error/ranking/coverage and optimistic sampled-oracle regret; no new policy selection or fitting.
- `analysis/integrity_audit.json`, `action_reproduction.json`, `cpu_reproduction.json`: paired-sample, provenance and local reproduction checks.
- `cloud/runtime_provenance.json`: selected resource/timing/stop metadata and archive hashes. Full private instance metadata and billing records remain outside the research archive.

The test set is now unblinded. Any subsequent method changes require fresh test
questions for a new independent confirmation. No reliable superiority claim is
supported yet. Intervals are pointwise and exploratory, not simultaneous bands.
`SHA256SUMS` covers every file here except itself.
