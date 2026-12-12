# Active STOP examples from frozen v68

Post-hoc replay of two previously evaluated MATH-500 questions. Both used Qwen3-0.6B, Apple MPS FP16 and seed 103307. The original holdout identified these examples. The replay reports the two cases descriptively.

| Question | Method | Decision | Answer-stage position | Total generated tokens | Final answer | Correct |
| --- | --- | --- | ---: | ---: | --- | --- |
| Triangle probability | voc_token_first | stop | 465 | 533 | 0.5 | 1 |
| Triangle probability | voc_balanced | cap | 512 | 578 | 1 | 0 |
| Triangle probability | no_early_exit | cap | 512 | 578 | 1 | 0 |
| Concentric regions | voc_token_first | natural_end | 287 | 351 | 20 | 0 |
| Concentric regions | voc_balanced | stop | 115 | 181 | 3 | 0 |
| Concentric regions | no_early_exit | natural_end | 287 | 351 | 20 | 0 |

6/6 rows reproduced the original model and policy identifiers, thinking hash, exit decision, exit position, token count and final answer.

[Graded records](report/per_attempt.csv) · [Raw traces](runs.jsonl)
