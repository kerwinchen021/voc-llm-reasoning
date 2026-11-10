# Measured GPU-dollar and response-time study

Collection source and controllers are frozen in c723f53.
SOURCE_BUNDLE.json records the actual bundle and file hashes without private host paths.

## Complete choices before outcomes

All 42 service configurations completed on the same 24 fresh development questions.
The six pilot/extension runs contain 1,008 saved causal decisions and 462 batches,
with zero runtime errors. CHOICES_RECEIPT.json records every run, count and
manifest/state hash. Batch outcomes have not been imported at this stage.

The three backbones are Qwen3-0.6B, 1.7B and 4B. Each has fixed continuation
allowances 0/128/512/1536 at batch sizes 1/4/8; only 0.6B additionally uses the
two registered, already trained VoC controllers. Model inclusion and extension
from eight to 24 questions followed the original elapsed-time rules only.

EXECUTION_HARDWARE.json proves a single Spot T4 session and verified stop.
PRICE_RECONCILIATION.json retains before/after reference rates; both snapshots
verify GPU USD0.2129/hour plus CPU/RAM USD0.10/hour. These are resource estimates
before credits and taxes, not a cloud invoice.

The [cumulative allocation audit](../allocation-audit-20261110-final.json)
passes the latest USD45 guard: 66,792 rounded cumulative seconds, with a
conservative planning amount of USD31.55333 including prior/network/storage
reserves. Stopped disks are retained and can still incur storage charges.

See [protocol](../../docs/MEASURED_COST_LATENCY_PROTOCOL.md),
[controlled efficiency views](../../docs/INFERENCE_EFFICIENCY_EXPERIMENTS.md) and
[CPU reproduction](../../docs/MEASURED_COST_LATENCY_REPRODUCIBILITY.md).
