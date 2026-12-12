# Five historical paper methods on MATH-500

The evaluation uses the same 50 questions, paired outer seeds 103303 and 103307, prompt, frozen Qwen3-0.6B checkpoint, FP16 Apple M5 MPS environment and Math-Verify grading as the previous paper-method evaluation. These questions have already been evaluated. All five configurations were fixed before running them on this cohort. Complete-system comparisons use identical problem IDs and seed labels. The methods use different sampling and stopping procedures.

| Method | Frozen setting |
| --- | --- |
| HALT-CoT | Check a short answer at paragraph ends. Stop if the first answer-token entropy is below 0.02 and a nonempty answer is extracted. This threshold comes from the team's development table. |
| Answer-convergence ES | Check at paragraph ends. Stop after 10 consecutive matching, nonempty answers. |
| NoThinking | Prefill the reasoning-close cue, then sample one full answer with a 512-token cap. |
| Self-Consistency | Generate four native samples, each with up to 1,024 thinking tokens and 512 answer tokens. Vote among extracted answers in fixed seed order. |
| Early-Stopping Self-Consistency (ESC) | Use the same four native samples in order, stopping after the first two if both have the same nonempty answer. Otherwise consume all four and vote. |

A missing final answer counts as incorrect. Voting ignores missing extractions, returns an invalid answer if all are missing and breaks ties by the first occurrence. Each question has two disjoint voting groups: (103303, 103311, 103313, 103317) and (103307, 103319, 103321, 103323). The first seed in each group is its outer paired seed. This gives two genuinely separate votes per question. Individual native samples are retained as evidence and excluded from the nine-method accuracy table.

The paragraph policies share native generation and trial answers until their decisions diverge. Each method is charged for all trials it consumed. SC and ESC reuse the same independently timed native samples. Their reported sequential costs sum only the samples each policy consumes. They do not represent the wall time of a parallel voting service. Repeated prefill, unsuccessful trial answers and final readouts contribute to measured cost. Four comparison policies reuse verified records from the prior 50-question run. Results report paired intervals resampled by question with the two outer seeds kept together.

[Team protocol](https://github.com/kerwinchen021/voc-llm-reasoning/blob/c80920308ffbae6075c45530bca4c86f3504eb36/runs/2026-11-21-mmlupro-485-m5-pro/ext-baselines-a/EXTERNAL_BASELINES_PLAN.md) · [Executable voting and stopping rules](https://github.com/kerwinchen021/voc-llm-reasoning/blob/c80920308ffbae6075c45530bca4c86f3504eb36/runs/2026-11-21-mmlupro-485-m5-pro/ext-baselines-a/analysis/eval_external.py)
