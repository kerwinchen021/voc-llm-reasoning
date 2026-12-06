# Local pilot results and raw logs

[Download the ZIP](local-trial-logs.zip) or [browse the file index](files.tsv). The archive contains 228 files, including 37 runtime and validation logs. Each path retains the original project layout, except for the runtime-test log under `diagnostics/`. The index lists uncompressed bytes, SHA-256 and the record count for each JSONL file.

| Experiment | Raw records in the ZIP |
| --- | --- |
| Qwen3 single-question budget check | 2 attempts, one per budget |
| Qwen3 10-question fixed-budget pilot | 20 attempts across two budgets |
| 10-question policy pilot | 10 states and 60 rollouts |
| Legacy controller | Original batch outputs and logs for the initial 50 questions and the extra 50 hard questions |
| Historical prompting, interrupted | 131 records over 22 question IDs in `results/v68-historical/qwen3.jsonl`, plus 3 development smoke records in a separate file |
| v68 studies and validation | Available stage, job and inference logs, smoke outputs, stop-example replay log and the synthetic fixture check |

The 131 records are a partial experiment. They are excluded from the [17-method leaderboard](../v68-remaining-baselines/RESULTS.md). The [original scored 800-attempt v68 table](../v68-token-first-800/all_800.csv) remains available separately. Some pilot predictions also occur in the historical replay archives and merged batches. Use the original IDs, methods, budgets and seeds to identify repeated measurements.

ZIP SHA-256 `01edafd02e4f6c3c4e140be25f705c10dd4539580cc51ce8aaff4ba390ac440d`

To inspect the archive in a fresh directory after cloning the repository:

```sh
unzip -t results/local-trial-logs/local-trial-logs.zip
unzip results/local-trial-logs/local-trial-logs.zip -d local-trial-logs
```
