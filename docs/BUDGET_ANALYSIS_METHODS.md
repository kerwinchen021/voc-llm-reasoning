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

## Descriptive diagnostics and staged imports

The optional `diagnose_budget_values.py` reports paired correctness-difference
prediction bias, MSE, fixed-bin calibration and token-differenceMAE. These are
noisy two-repeat targets, not a calibration guarantee. It separately reports an
optimistic oracle selected on the same two-repeat means and a leave-one-repeat-
out selector evaluated on the other repeat. Neither is deployable or a new
primary endpoint. These diagnostics do not retrain or choose any policy.

`import_budget_archive.py` has explicit training, choices and full stages.
Training/choices stages reject held-out rollout/summary files. They import
training labels and models, then saved test states for a pushed Git seal;
full import follows that seal. Unsafe paths, nonregular/duplicate members and
any change to an already imported raw file fail. Archived model/trial source
snapshots come from the recorded deployed Git commit, preservingA/B differences.

The absolute cost/accuracy and solo-latency figures show all four measured fixed
rules as squares and their best convex-mixture reference as a dashed envelope.
This is the analytically computed expected performance of mixtures of measured
rules, not an additional sampled observation or a fitted response curve. It
prevents a weak line connecting dominated fixed rules from overstating a learned
controller's advantage. All learned operating points remain at measured means.

Within-prefix utility ranking compares every pair of available budgets using
raw predicted gain-minus-token-cost scores at price.1. Observed ties are
excluded and agreement is averaged within each question before averaging
questions. Correlated action pairs are not treated as independent binomial
trials; this is a descriptive diagnostic, not a new significance claim.

The conditional tail50 [supplement](BUDGET_SUPPLEMENT_PROTOCOL.md) reuses exactlyB's
models and training data. Pooling is accepted only for the original150 primary
plus50 tail, identical model hashes and320 training groups, with disjoint state
and question identities. Pooled contrasts are explicitly not marked primary;
figures saySUPPLEMENTARY and per-questionCSV retains each source cohort.
The original primary endpoint remains unchanged. Runtime-conditioned extension
intervals have no adaptive-stopping guarantee.

## Full-budget selection secondary replay

The separately registered [full-budget selection](FULL_BUDGET_SELECTION_PROTOCOL.md)
is pilotA-informed and frozen before reading anyB/C outcomes. Its two320-question
models and exact source are sealed in161c8e8. The isolated CPU helper reads only
causal prefixes and records52 new choices beside the unchanged actor; it never
opens answer/rollout files or generates branches. CPU dispatch is profiled on
the same4-vCPU VM. This is offline policy replay before outcome inspection,
not another online intervention experiment.

`audit_full_budget_choices.py` checks committed model/source/registry/launcher
bytes and complete choice/state manifests, reproduces every new choice, and
can repeat both training fits. The outcome-free audit is sealed before full
import. `analyze_budget_trial.py --secondary-choice-audit PATH` overlays these
choices in memory, verifies their raw hashes and retains all108 policies.
Pooling additionally requires both cohorts' secondary audits and identical
sealed models. Neither original state files nor original policy costs change;
a unit test verifies unchanged original policy means and bootstrap intervals.

Every secondary contrast has `primary=false`; only newVoCλ.1 versus original
VoCλ.1 is marked the prespecified secondary comparison. Fixed512/1536 and
matched new blind/confidence comparisons are also exported. Original150,
tail50 and pooled200 remain separate scopes. A separate figure includes every
full-cap price of both VoC models and the matched blind, plus four confidence
caps and fixed budgets. All caps and negative points remain inCSV/JSON.
Secondary contour rendering requires both original integrity audits and the
choice audits; the main evaluation weight remains.1.
The same optional choice audit can be passed to `diagnose_budget_values.py`
to describe the secondary model's noisy gain/cost errors and within-prefix
ordering on the identical outcomes. Oracle contrasts are labeled secondary;
these diagnostics do not select another model, price or endpoint.
