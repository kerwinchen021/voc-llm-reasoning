# Repeated fixed-plan study

Updated 2026-11-15 01:23 UTC (2026-11-14 20:23 EST).

The real RTX 3090 acquisition contains 96 training questions with four repeats,
48 validation questions with two repeats, and 96 evaluation questions with two
repeats. Every repetition offers STOP, cap 256 and cap 384 from the exact same
128-token reasoning prefix. The 2,016 independent action records, frozen model,
validation lock and pre-outcome decision seals passed the full trace audit.
All 14 official-source DEER adaptation runs are complete and audited.

| Validation-frozen method | Accuracy | Mean full generated tokens |
| --- | ---: | ---: |
| VoC | 77.08% | 535.30 |
| Same-feature internal gain control | 77.60% | 591.72 |
| DEER adaptation | 76.04% | 562.23 |
| Fixed384 | 77.08% | 603.99 |

Question-clustered paired 95% intervals retain both evaluation repeats:

- VoC minus DEER accuracy: +1.04 pp, interval [-4.17, 6.25] pp. Relative
  token savings: 4.79%, interval [-5.60, 13.81]%. Neither endpoint establishes
  an external-method improvement.
- VoC minus internal control accuracy: -0.52 pp, interval [-3.13, 1.56] pp.
  Mean token savings: 56.42, interval [35.49, 77.06]. Cost reduction is supported;
  quality preservation has not been certified by a registered noninferiority test.
- Repetition and semantic features did not improve held-out gain-prediction MSE.
  The training-only constant fold-mean diagnostic also exposes weak gain signal.

Two internal evaluation action outputs hit the 4,096-token final-answer cap;
neither is selected by the primary VoC, internal control or Fixed384 policies.
All DEER evaluation outputs complete. Its 4,445 discarded trial-answer tokens are
included. A vLLM worker shutdown warning occurs after all external runs complete;
both parent jobs exit zero and all archived trace checks pass. The log is retained.

## Evidence

- `complete-acquisition.tar.gz`: raw runs, exact features, sealed decisions and
  whitelisted runtime records; SHA256 in `ANALYSIS_PROVENANCE.json`.
- `SOURCE_BUNDLE.json`, `EXECUTED_SOURCE_COMMIT`, `SOURCE_AUDIT.json`: immutable
  source/input index and comparison to the executed Git tree.
- `ENVIRONMENT.json`: hardware, software and execution limitations.
- `analysis/RESULTS.json`: primary contrasts and external cost audit.
- `analysis/pilot-audit/AUDIT.json`: exact prefixes, seeds, costs and replay checks.
- `analysis/FOLLOWUP_DIAGNOSTICS.json`: token tails, relative savings and explicitly
  exploratory sample-size calculations; not a registered confirmation design.
- `figures/`: five data-derived figures in PDF, SVG and PNG, plus input hashes.

Acquisition timings include counterfactual branches and engine reloads. They are
not deployment-latency speedups. This is one backbone and one task family; the
evaluation questions are now development-exposed for any future optimization.

The executable analysis entry points are `scripts.analyze_external_controls`,
`scripts.repeated_followup_diagnostics` and `scripts.plot_repeated_evidence`.
Use their command-line help and the recorded provenance for exact inputs.
