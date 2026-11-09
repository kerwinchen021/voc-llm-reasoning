# Gain/cost controller study — completed and audited

The original **50-question primary** study and a separately registered
**100-question supplementary** study completed 336 and 642 paired rollouts,
respectively, without runtime/checkpoint errors. The 150-question pooled result
is supplementary and does not replace the primary endpoint.

The primary λ=.1 policy obtained **61% accuracy / 1008.09 generated tokens**,
versus Continue's **66% / 977.93**. Its same-budget gap against all baseline
mixtures was −6.00 percentage points (exploratory 95% interval −15.00 to −.89).
The main method did not improve the primary frontier.

In the supplementary pooled analysis, λ=.1 obtained **67% / 1005.54 tokens**
versus Continue's **68.33% / 933.42**. The λ=0 point reached **69% / 962.80**,
but its same-budget gap +.67 pp has an interval of −4.67 to +3.59 pp. This is
not evidence of a reliable or universal advantage; λ=0 is not a replacement
for the prespecified λ=.1 primary point.

## Data, decisions and audits

- `run/`: 100-question training acquisition, frozen models and original 50 test
  questions. Training has 1292 paired rollouts, 70 fit / 30 calibration, and
  707278 generated tokens including prefixes. All official grades reproduce.
- `supplementary-run/`: unchanged frozen models and 100 additional questions.
- `integrity-*.json`: official pinned grading, token/seed/membership checks and
  reproduction of all 2850 saved lightweight-controller decisions.
- `diagnostics-*.json`: noisy value/ranking, relative residual-width coverage
  and correctly labeled optimistic / leave-one-repeat-out oracle diagnostics.
- `ablation-models/`, `ablation-choices/`, `ablation-analysis-*.json`: CountsOnly
  and NoVerify models and choices sealed before reading outcomes. These are
  secondary offline token replays; local CPU dispatch is not VM latency.
- `UNBLINDING_RECORD.json`: both cohorts remained outcome-blind through pushed
  seal commit `fc313e800cb2b2198dd18323e497cd82c70a2cc4`.
- `POOLED_COMPARISON_MANIFEST.json`: exact derivation manifest for concatenating
  disjoint raw cohorts. Derived JSONL is reproducible from the two originals;
  it is not duplicated here.
- `interrupted-first-attempt/`: failed engineering attempt, excluded from
  formal training/scoring but included in the runtime budget.

## Figures and machine-readable comparisons

Each directory contains all 24 policy means, the 20000-draw paired-question
analysis JSON, and PNG/PDF/SVG token, latency and same-quality figures:

| Role | Analysis and figures | All policy means |
| --- | --- | --- |
| Primary, 50 | [analysis-primary](analysis-primary/) | [CSV](analysis-primary/policy-points.csv) |
| Supplementary, 100 | [analysis-supplementary](analysis-supplementary/) | [CSV](analysis-supplementary/policy-points.csv) |
| Pooled supplementary, 150 | [analysis-pooled](analysis-pooled/) | [CSV](analysis-pooled/policy-points.csv) |

Raw files are unchanged; summary regeneration was performed on analysis copies.
All λ points, negative gaps, invalid answers and unreachable targets remain.
An infeasible bootstrap draw suppresses that interval and its feasibility
fraction is reported, rather than silently discarding the draw.

## Expense and reproduction

`cloud/` contains sanitized start/stop metadata. Both VMs were freshly verified
TERMINATED, routers empty and export port 8080 closed before unblinding.
Current-round cumulative allocation, including failed attempts, was 18391
rounded GPU seconds (5.11 hours), below its 28800-second guard. Reserving USD10
for prior rounds plus USD1/hour and USD2 network/storage gives a conservative
planning total of USD17.11, not a final invoice or billing guarantee. Two boot
disks remain and continue to incur storage costs.

Private full instance and billing information is excluded. Backbone weights
are excluded; only lightweight JSON controllers are versioned. See the
[complete results and next compute estimate](../../docs/GAIN_STUDY_RESULTS.md),
[protocol](../../docs/GAIN_STUDY_PROTOCOL.md),
[CPU reproduction guide](../../docs/GAIN_STUDY_REPRODUCIBILITY.md),
[training-noise diagnostic](../../docs/GAIN_TRAINING_DIAGNOSTICS.md) and
[progress log](../../docs/PANFENG_PROGRESS.md).
