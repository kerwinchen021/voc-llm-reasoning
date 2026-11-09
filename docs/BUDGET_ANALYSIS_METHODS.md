# Frozen budget-trial audit and analysis

Registered implementation addendum, 2026-11-09, while pilotA was still running
and before anyA held-out accuracy was read. It implements the analyses already
specified in both budget protocols; it changes no model, cohort or endpoint.

## Integrity before numbers

`scripts/audit_budget_trial.py` requires a Git commit with unchanged model bytes,
selection reports, test plan/config/data, per-question policy choices and exact
trainer snapshot. It rejects incomplete or fixture runs, duplicate/missing paired
budget rollouts, changed seeds, mismatched official questions/gold, exceeded
budgets, inconsistent input/generated-token ledgers and training/test overlap.
Every failed or invalid answer is kept in the denominator. It repeats the entire
training-only selection and model fit on CPU using the archived source, then
reproduces every saved decision to numerical tolerance1e-8. It never edits raw
files. Official pinnedGSM8K parquet hashes are recorded independently.

A schema1 logging detail was found using **training data only**: `execute()`
stores a reference to its prefix list, and later appends continuation tokens.
Consequently `intervention_prefix_token_ids` records the post-continuation prefix.
The original submitted prefix is unambiguously reconstructed fromState's prompt
and reasoning token IDs. The auditor checks the legacy field against that prefix
plus continuation and separately reconstructs both calls' input-token counts.
This does not change executed prompts, answers or model input features. The
already deployed core and all raw bytes remain frozen forA/B comparability.

## Estimands and uncertainty

`scripts/analyze_budget_trial.py` averages two rollout repeats **within question**
for each saved policy. It charges the shared prefix once, plus the selected
continuation and complete final answer. Full input tokens are also exported.
Solo latency adds prefix wall time, the selected single-request action/finalizer
wall time and the measured policy controller CPU time. Training batch timing is
excluded from deployment latency. Token utility and latency are reported
separately: `U = accuracy − .1 × full generated tokens /1024`; `J =1−U`.
The registered weight.1 is identical for all points, independent of policyλ.

Use20000 shared multinomial question-bootstrap draws, NumPy seed42. They preserve
pairing across all policies and baseline outcomes. Report percentile95 intervals
for means, paired contrasts, and the ratio of resampled mean token costs.
These are pointwise intervals, without correction for scanning56 operating
points; they characterize question sampling over two saved seeds, not arbitrary
future LLM randomness. Keep the predeclared VoCcap1536λ.1 versusFixed512 primary
contrast regardless of its sign. All prices, caps, collisions and dominated
points are included in JSON/CSV. No selection by test scores.

For matched-budget comparison, solve the accuracy-maximizing mixture of all four
fixed rules subject to mean generated tokens no greater than the VoC point.
Enumerating all single rules and every two-rule mixture solves this linear
program. The means and target are jointly resampled. If any bootstrap draw has
no feasible mixture, keep its infeasibility in the reported fraction and return
a null unconditional CI; never silently drop that draw. Sample envelope gaps
are diagnostics and do not establish universal superiority over other methods.

## Figures and preserved data

`scripts/plot_budget_trial.py` exportsPNG300dpi, PDF andSVG from the audited
analysis. Main view shows measured accuracy versus actual full tokens and the
relative cost-saving/accuracy-change exchange. Separate plots show four actual
budget caps with the sameλ.1 loss, and solo-latency/accuracy. The main exchange
view shows paired marginal intervals at the prespecifiedλ0/.1/.8 highlights;
full intervals for all points remain inCSV/JSON. Thin connections are reading
guides between discrete measured points; there is no smoothing, jitter,
synthetic illustration, forcedU or extrapolation. Coincidentλ labels are joined.

PilotA and expandedB remain separate studies with different models and disjoint
held-out questions. They are never pooled as one new primary endpoint. The old
50/100/150-question results and failedCrossfit gate remain visible. A larger cap
lets an adaptive controller choose a smaller action, so a useful adaptive loss
curve may flatten; aU-shape is not a required finding or a proof of improvement.
