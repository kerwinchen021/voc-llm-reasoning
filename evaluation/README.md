# Evaluation

The fixed-budget harness in `voc_baseline/` now logs per-attempt correctness,
generated tokens across both phases, input tokens submitted to both calls,
inference duration, solver duration, and parse/runtime errors. Missing,
truncated, wrong, and runtime-failed answers all remain in the denominator.
Costs of failed calls may be incomplete and are explicitly flagged; summary
cost averages identify the number of fully measured attempts. Grading or
runtime errors prevent a run's score from being marked ready for reporting.

GSM8K uses exact numeric/rational comparison after extracting the final box,
GSM-style final delimiter, or a bare number. It never searches reasoning for
the gold value. MATH-500 uses the optional upstream Math-Verify package for
symbolic equivalence, plus normalized exact text for textual answers. The
upstream integration has not been exercised here. An unparseable gold is
flagged, not silently treated as a valid incorrect answer.

Only the final-answer phase is scored. The output format is deliberately
explicit; inspect invalid answers on validation data before freezing it.
Multi-seed accuracy is pooled over attempts, not an uncertainty estimate.
`python -m voc_controller tradeoff` adds paired question-bootstrap development
intervals, full generated-token frontiers, randomized fixed-policy mixtures,
cost-weight sweeps and token-only training-cost amortization scenarios.
Controller calibration and noisy sampled-oracle diagnostics are implemented;
they have not yet been validated on independent online test problems.

The final project evaluation still requires:

Final evaluation must include held-out GSM8K and MATH-500 problems.

Report answer accuracy against total measured inference cost, action-value
calibration, and regret relative to an offline rollout-based oracle.
Declare the oracle's candidate actions, continuation policy, sampling
budget, cost definition, and estimation uncertainty.

Track generated tokens, tool usage, controller overhead, final-answer
generation, restarts, and end-to-end latency. Keep distinct raw resource
measures as well as any declared combined cost; do not add unlike units
without an explicit normalization.

Run ablations for verification, counterfactual training, and budget
awareness. Keep model and evaluation settings comparable and document
any action/tool differences between methods.

Include every attempted example, counting missing/invalid answers as
failures rather than silently excluding them. Report parse/runtime errors
separately. Development results and plots are archived under `artifacts/`;
they are not the final held-out evaluation. See
[the research plan](../docs/TRADEOFF_RESEARCH_PLAN.md) for evidence requirements,
cost exclusions and the independence limitations of the calibration replay.
