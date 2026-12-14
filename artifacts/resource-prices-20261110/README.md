# Verified regional resource prices

Official Cloud Billing Catalog API snapshot, captured2026-11-10 UTC, for
`us-east4-a`, one Spot NVIDIA T4 and `n1-standard-4` (4vCPUs,15GiB RAM).

| Resource | Public rate | Count | Hourly subtotal |
|---|---:|---:|---:|
| T4 Spot GPU | USD0.2129/GPU-hour | 1 | USD0.2129 |
| N1 Spot vCPU | USD0.01663/vCPU-hour | 4 | USD0.06652 |
| N1 Spot RAM | USD0.002232/GiB-hour | 15 | USD0.03348 |
| GPU + CPU + RAM | | | **USD0.3129/hour** |

The selected SKUs are effective2026-11-09 08:00UTC. `VERIFIED.json` records
IDs, units, effective/capture times and source hashes. `selected-skus.json`
retains all11 matching regional SKUs, including alternatives not used; the
verifier rejects on-demand/commitment/DWS rates for a Spot experiment. Seven
catalog page hashes cover33,567 scanned SKUs. Full page responses remain in
ignored local outputs, with no authentication material in those responses.

The free Cloud Billing API was enabled to read the catalog. Authentication
used official CLI OAuth held in process memory; no API key was created and no
billing account association was changed. [Google API pricing](https://cloud.google.com/billing/v1/pricing)
and [catalog method](https://docs.cloud.google.com/billing/docs/reference/rest/v1/services.skus/list).

These are public resource-rate estimates before credits/taxes, not an actual
invoice or remaining coupon balance. Catalog responses may be up to12 hours
old. Recapture around the new experiment and retain measurement timestamps.
Model loading, idle, disk and network/session charges remain separate from
warm-serving per-question costs. The original USD30 guard used the conservative
USD1/hour envelope. The user's subsequent cumulative USD35 then USD45
authorizations are recorded in the [budget history](../../docs/CLOUD_RECOVERY_20261110.md).
The conservative hourly coefficient and all previously spent seconds remain;
this price snapshot itself never authorizes extra spending or resets the ledger.
