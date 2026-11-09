# ExpandedB: actual reasoning-budget study (running)

Cumulative user-approved limitUSD30, including earlier spending. One private
T4Spot, no parallelGPU. The source snapshot is4ef05a939b5326de9baa3baf43ed09d913e680c0.
100 new official training questions are being collected; old200 + pilotA20 +
new100 will fit320-question budget-aware and matched-data budget-blind models.
The new test bank excludes every old cohort, including the original200 bank.
Test size200/150/100/50 will depend only on remaining time and pilotA runtime.

Extra reasoning0/128/512/1536 after a256-token prefix; complete final answers4096;
two actual paired rollouts per available budget. Training batches, test solo.
No pilotA test scores were read to design or tuneB. Models, plans and raw data
will be sealed before outcome inspection. No performance claim yet.

[Registered protocol](../../docs/BUDGET_LARGE_PROTOCOL.md) ·
[Analysis methods](../../docs/BUDGET_ANALYSIS_METHODS.md) ·
[Progress](../../docs/PANFENG_PROGRESS.md)
