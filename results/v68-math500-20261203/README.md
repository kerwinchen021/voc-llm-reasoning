# Frozen v68 transfer to MATH-500

The primary comparison is `voc_balanced` versus `no_early_exit` on the frozen 50-question MATH-500 holdout. Both use Qwen3-0.6B FP16 and the same sampled thinking prefix per question and seed. The other comparisons are `voc_accuracy_first`, `voc_token_first`, `fixed_cap_256`, and `confidence_w16_p90`. Seeds are 103303 and 103307. All six methods run sequentially on the same Apple M5 GPU.

- [Frozen IDs and dataset hashes](holdout/manifest.json)
- [Development smoke results](dev/RESULTS.md)
- [Per-attempt predictions, decisions and costs](holdout/report/per_attempt.csv)
- [Final scored results](holdout/RESULTS.md) (created after all 600 rows pass validation)

Evaluation runtime comes from [the integration commit](https://github.com/kerwinchen021/voc-llm-reasoning/tree/585a68e3b387f8cc9bd31d000ede63f7e97a235f). The frozen model is [Panfeng's v68](https://github.com/kerwinchen021/voc-llm-reasoning/tree/7ab85d885d0f7b6b1d67e468a0409eb43c3e3702). Only the [confidence baseline patch](confidence-v68.patch) was added locally. At each position after 16 emitted greedy tokens, the rule stops when the geometric mean of the last 16 token probabilities reaches 0.90. Its window and threshold were set before the run. The no-early-exit comparison uses the same thinking stage, greedy answer cap and final-answer readout as the controller. The fixed-cap comparison sets the answer cap to 256. Reported absolute timings apply to this machine.

The smoke test uses two questions outside all historical and reserved IDs. Holdout scoring uses Math-Verify 0.9.0 and the official pinned gold file. Missing answers count as wrong. Accuracy averages both seeds within each question. Cost includes the complete solve. `summarize.py` verifies coverage, token accounting, shared prefixes and the scored prediction-file hash before producing the report.
