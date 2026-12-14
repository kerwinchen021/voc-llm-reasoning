# ExpandedB: frozen320-question models;150-question test running

100 fresh official-train questions produced800 paired budget rollouts without
runtime/checkpoint errors. Budget-awareVoC and matched-data budget-blind models
were fitted on old200 + pilotA train20 + new100 =320 unique training questions.
Official grading of all800 new outcomes and both completeCPU refits passed;
maximum numerical difference5.55e−17. No new held-out outcome was inspected.

The timing-only rule froze150 new official test questions before generation.
The bank excludes all previous cohorts and the entire original200 test bank.
Models, selection reports, exact source snapshots, training labels, test plan,
configuration and data are sealed here before unblinding. Test results and
figures are pending, so this is not a performance claim.

Extra reasoning0/128/512/1536 after a256-token prefix; complete final answers4096;
two actual paired rollouts per budget. Training batches, evaluation solo with
no prefix caching. Source4ef05a939b5326de9baa3baf43ed09d913e680c0.

The conditional final50 supplement reuses these exact model bytes without
refitting, only if remaining cumulativeUSD30 resources permit. Its results
remain supplementary; the150-question primary never changes.

[Protocol](../../docs/BUDGET_LARGE_PROTOCOL.md) ·
[Conditional supplement](../../docs/BUDGET_SUPPLEMENT_PROTOCOL.md) ·
[Analysis methods](../../docs/BUDGET_ANALYSIS_METHODS.md) ·
[CPU reproduction guide](../../docs/BUDGET_REPRODUCIBILITY.md)
