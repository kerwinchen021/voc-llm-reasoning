# Pinned 8B hardware preflight

Updated 2026-11-15 01:23 UTC (2026-11-14 20:23 EST).

DeepSeek-R1-Distill-Llama-8B at revision
`6a6f4aa4197940add57724a7707d069478df56b1` completed separate-process
prefix generation, frozen feature extraction and action generation on an RTX 3090.
Only eight existing training questions were used. Answers were not graded.
This establishes hardware and protocol feasibility, not multi-model performance.

| Check | Observed result |
| --- | --- |
| Prefix stage, including engine load | 38.38 s |
| Feature stage, including model load | 10.33 s |
| Outcome stage, including engine load | 214.70 s |
| Recorded actions | 24: 20 independent generations and 4 STOP aliases |
| Full generated tokens, excluding aliases | 16,697 |
| Final-answer cap hits, excluding aliases | 1 |
| Hidden-state shape | 8 × 4,096; all finite |
| Whole-GPU sampled peak | 20,488 MiB, sampled every 2 seconds |

All three stage exit codes are zero. `AUDIT.json` verifies raw hashes, exact
prefixes, registered action RNG streams, token counts, aliases and stage ordering.
`raw-preflight.tar.gz` preserves the raw records, memory samples, downloaded weight
hashes and runtime logs. `SOURCE_AUDIT.json` verifies the delivered source against
commit `68f1cec6ff739ca5185bcc9e97733493fadb50fe`.

Reproduce the CPU audit after extracting the archive with:

```sh
python -m scripts.audit_backbone_preflight --root EXTRACTED_DIRECTORY --destination NEW_AUDIT.json
```

Memory reported by the parent vLLM process does not include its GPU worker;
the whole-device samples are supplied separately and are not an instantaneous peak.
Future timing comparisons must remove acquisition-only reloads and match service conditions.
