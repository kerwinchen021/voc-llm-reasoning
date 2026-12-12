# Independent replication of learned versus randomized stopping

The initial comparison on 100 MATH-500 questions found a 3 percentage point advantage for v68 with a paired 95% interval of −1 to +7.5 points. This follow-up was designed after that result. The primary replication result will use only the 123 remaining questions in the pinned benchmark that have no recorded exposure in the local evaluations. This protocol precedes replication inference.

## Sample and policies

Use all 123 eligible problems, completing the original shuffled list of 223 eligible IDs. The 377 exclusions are the previously recorded 153 exposures, 24 development questions, 100 questions from the fixed-cap comparison, and the initial 100-question randomized-stopping comparison. The replication and initial comparison have disjoint question IDs. Held-out status refers to these local experiments; model pretraining exposure is unknown.

Run three frozen policies under Qwen3-0.6B FP16 on the local Apple GPU: token-first v68, state-blind randomized stopping, and a reference with early exit disabled. All have a 512-token answer-stage cap, common prompts, prefix sampling, greedy continuation and final-answer procedure. The two seeds are 103303 and 103307. Reuse the original random policy's exact development-calibrated early assignment probability 2750/11831 and stopping depths 37, 44, 51, 62, 80, 203, 239 and 326. Round half-up at the cohort size of 123, giving 29 early assignments per seed. Use the original allocation salts and counterbalanced method ordering. Natural completion can preempt a scheduled stop. Freeze the assignment for all 738 real solves before generation.

## Analysis

The primary contrast is v68 accuracy minus randomized-stopping accuracy on all 123 new questions. Require a realized random-to-v68 mean generated-token ratio between 0.95 and 1.05 inclusive, and a lower paired 95% accuracy bound above zero to support higher accuracy at comparable cost. Use a percentile bootstrap with 20,000 draws, seed 20261206, resampling whole questions and retaining both seeds and all three policies. Grade the completed dataset with the pinned Math-Verify scorer. Compare accuracy, end-to-end wall time including controller overhead, and generated tokens, measured over thinking, answer and readout. Check paired thinking-prefix hashes, revisions, coverage and actual stopping depths.

Report active stops and how often disabling early exit changes a correct answer to an incorrect one or vice versa, along with cases in which correctness is preserved. Report mismatched costs or an inconclusive interval under the same criteria as the original experiment. Stop at this fixed sample size regardless of results. A 223-question combined summary may describe outcomes across both samples, with the first 100 clearly identified as the study that motivated this replication. The independent test for this follow-up uses the new 123 alone.

[Original calibration](../v68-randomized-stopping/dev/calibration.json) · [Original study](../v68-randomized-stopping/test/RESULTS.md)
