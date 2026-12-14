# Full-answer + Verify v2 development pilot

Same 20 GSM8K train questions and frozen Qwen3-0.6B revision as the first pilot.
One 256-token checkpoint, two repeats, 4096-token answer allowance, full solution
prompt and explicit FP16 on one T4 Spot. Completed 2026-11-09 UTC.

All 130 rollouts are gradable and EOS-terminated. Verify ran twice on each of
5 eligible states. The five checked arithmetic claims were all true. Verify and
Continue both achieved 9/10 on the matched subset; this is not evidence that
Verify outperforms Continue. This is development data, not independent online
policy accuracy or a full baseline comparison.

See [the comparison report](../../docs/PILOT_20_V2_RESULTS.md).
`collection/` and `controller/` preserve original cloud files. Input hashes and
source fingerprint were verified against commit `b593857`; CPU controller
training reproduces within floating-point tolerance. No base weights are stored.

Model and dataset snapshots, exact token prefixes, sampling seeds and measured
costs are recorded in the collection manifest/JSONL. Upstream source is
`openai/gsm8k`; review its terms for further use/redistribution.

```bash
python -m voc_controller train --input artifacts/long20-v2-20261109/collection --output outputs/long20-v2-reproduced-001
```

The accuracy bootstrap uses questions as clusters, not individual repeated
rollouts. The all-zero Verify-minus-Continue sample differences yield a
non-informative degenerate bootstrap; no zero-uncertainty claim is warranted.
Actual cloud invoices remain unverified; cost estimates are not billing data.
