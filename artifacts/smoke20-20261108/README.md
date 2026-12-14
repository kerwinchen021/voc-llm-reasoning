# Real GPU development pilot — 2026-11-08

Twenty GSM8K training questions, one 256-token checkpoint each, two repeats,
frozen Qwen/Qwen3-0.6B on a T4 Spot GPU. This is a development smoke run,
not held-out benchmark evidence. See [the full report](../../docs/PILOT_20_RESULTS.md).

`collection/` and `controller/` preserve the original cloud files. The 120
rollouts share 20 questions: 88 invalid answers and zero eligible VERIFY states
limit interpretation. The controller was trained on 13 questions and calibrated
on 7. Base model weights were frozen and are not stored in this directory.

Model/dataset resolved revisions, exact prefix token IDs, RNG seeds, measured
costs and source SHA-256 are in the collection manifest and JSONL records.
The source fingerprint matches commit `3c0c6ae`; deployment/config is `78543f2`.
Later native-BF16 selection fixes did not alter this saved experiment.

GSM8K source: `openai/gsm8k`, revision recorded in `collection/manifest.json`.
Review the upstream dataset's terms for redistribution or further use.

To retrain the CPU controller from the repository root:

```bash
python -m voc_controller train --input artifacts/smoke20-20261108/collection --output outputs/smoke20-reproduced-001
```

Use a fresh output directory. Validation/calibration diagnostics are not
independent online accuracy. The final invoice was not available when recorded;
any cost estimate in the summary is not a billing statement.
