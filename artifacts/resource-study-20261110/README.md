# Measured GPU-dollar and response-time study

**Complete and audited: 24 shared development questions, 42 real service configurations,
1,008 requests and 462 batches.** Collection source is frozen in c723f53.
The complete manifest/state choices were pushed in f7bc35840c4fb14f40fd31be3a6e64a077292910
before batch outcomes were opened. All official grades, frozen choices, source,
token/call accounting and physical timing reproduce.

The three fixed-revision backbones are Qwen3-0.6B, 1.7B and 4B. Each has fixed
continuation allowances0/128/512/1536 at batch1/4/8; only0.6B additionally has
the two registered VoC controllers atlambda.1. This is a fresh development
resource study; it does not replace the B150 independent primary evaluation.
Model inclusion and extension from8 to24 questions used only elapsed time.

![Measured budget envelopes](envelopes/resource-envelopes.png)

[Full findings](../../docs/MEASURED_COST_LATENCY_RESULTS.md) ·
[Equal accuracy](controlled-comparisons/equal-accuracy.png) ·
[Equal money/time](controlled-comparisons/equal-resources.png) ·
[Same-backbone joint constraints](controlled-comparisons/joint-resources.png) ·
[All-backbone joint constraints](controlled-comparisons/joint-resources-all-backbones.png) ·
[Pure observations](envelopes/measured-cost-accuracy.png).
Each figure has matching PDF/SVG exports. Red envelope peaks are descriptive
expected mixtures; teal/red-star VoC measurements remain separately marked.
Mixtures assume warm model pools and zero model-switch/loading/idle overhead.

- `INTEGRITY_AUDIT.json`: official grading, frozen decisions, immutable choices,
  timing, resources and exact-token prefix agreement.
- `CHOICES_RECEIPT.json`, `run/IMPORT_CHOICES.json`, `run/IMPORT_FULL.json`:
  the choices-before-outcomes sequence, original archive and file hashes.
- `run/`: all six original manifests, causal states and raw batch outcomes;
  complete pilot and extension records remain separate.
- `envelopes/measurements.csv`: every measured point and pointwise accuracy interval.
- `envelopes/envelopes.json`: blue budget curves, red peaks and all LP weights.
- `controlled-comparisons/comparison-provenance.json`: equal-quality,
  equal-budget and joint-cap surfaces; negative and infeasible comparisons retained.
- `PURE_CONFIGURATION_CONTRASTS.json`: 25 explicitly descriptive pure comparisons.
- `SOURCE_BUNDLE.json`, `EXECUTION_HARDWARE.json`, `PRICE_RECONCILIATION.json`:
  frozen source hashes, actual T4 Spot hardware and common reference prices.
- `CLEANUP_VERIFIED.json`, `LOCAL_VALIDATION.json`, `FIGURE_VALIDATION.json`:
  stopped resources, relevant unit tests and figure/unchanged-number checks.

Official before/after rates agree: GPUUSD.2129/hour plus CPU/RAMUSD.10/hour.
The full E session resource estimate isUSD1.35975 before credits/taxes,
excluding storage/network. Seven-session cumulative conservative planning
occupancy isUSD31.55333 including reserves, below the latest totalUSD45.
Neither figure is the project invoice or verified promotional credit balance.
Both GPU VMs are stopped; routers/reserved addresses are0. Retained disks
can still incur storage charges. [Allocation audit](../allocation-audit-20261110-final.json).

[Protocol](../../docs/MEASURED_COST_LATENCY_PROTOCOL.md) ·
[Controlled-view definitions](../../docs/INFERENCE_EFFICIENCY_EXPERIMENTS.md) ·
[CPU reproduction](../../docs/MEASURED_COST_LATENCY_REPRODUCIBILITY.md).
