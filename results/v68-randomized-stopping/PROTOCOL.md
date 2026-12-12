# Does v68 choose better places to stop than a state-blind schedule?

Recorded December 4, 2026, before generating new development or test predictions. The earlier 100-question fixed-cap comparison motivates this separate experiment. Its questions are excluded from this test.

## Comparison and cohorts

Compare the frozen token-first v68 policy with a randomized stopping schedule that receives no question text, difficulty, model state or confidence. Both can generate at most 512 answer-stage tokens. Include a third arm that always allows the full 512 and exits naturally if the model finishes earlier. All arms share the Qwen3-0.6B checkpoint, sampled thinking prefix per question and seed, greedy answer decoding, and final readout. At a scheduled stop, use the same forced-answer operation as a learned stop, even when the prefix already contains a boxed answer. Natural completion can preempt a scheduled stop.

Use the preceding experiment's 24 development questions and its saved v68 outputs for calibration. Draw 100 test questions without replacement from the remaining 223 eligible questions in the pinned MATH-500 dataset. Exclude the 153 previously exposed questions, the 24 development questions and all 100 questions from the preceding fixed-cap test. Shuffle sorted eligible IDs with Python seed 20261205. The two inference seeds are 103303 and 103307. Test inference consumes question text without the gold answers.

## Freeze the random policy using development cost

Use all eight active-stop depths observed among the 48 development v68 attempts. Assign them in balanced random order to the 24 development questions separately for each seed. On every development question and seed, measure actual generated tokens for that early-stop schedule and for the full-512 arm. Tokens include thinking, answering and final readout. No correctness signal enters calibration.

Let F, E and V be the development means for the full-cap, scheduled-early and v68 policies. Fix the early-assignment probability at (F − V)/(F − E), clipped to [0, 1]. A nonpositive denominator makes calibration invalid. For each test seed, randomly assign the nearest integer to 100 times this probability (ties round up) to receive a sub-512 stopping depth. Balance those depths across the eight observed development values. The remaining questions receive the full allowance. Hash-based assignments use only IDs, seeds and fixed salts. Save the complete schedule before producing test predictions. The calibration targets mean generated cost. Report the actual stop counts and depths, which can differ between policies.

## Outcomes and inference

The primary contrast is v68 accuracy minus random-schedule accuracy, in percentage points on the 100 test questions. The unit of resampling is a whole question, keeping both inference seeds and all policies together. Use a two-sided 95% percentile interval with 20,000 question bootstrap draws and seed 20261205. Report evidence for better stopping choices against this schedule only if the realized random-to-v68 mean generated-token ratio is within 0.95–1.05 inclusive and the lower accuracy interval is strictly above zero. Report an inconclusive or cost-mismatched result as observed. The interval describes variation over questions for the prespecified schedule realization.

Report end-to-end wall time, controller overhead, tokens, wins and losses. Use the full-512 arm as a secondary probe. For each stopping policy, compare the answers on its actual stops with what the shared reasoner produced when allowed to continue. Report how often stopping helped, hurt, or preserved correctness. These within-policy subsets depend on the decisions taken. The primary comparison uses every question and seed.

Freeze the calibration and test assignments before test inference. Run all three arms on the same local MPS device at FP16 in counterbalanced order. Verify paired thinking hashes, revisions, assigned depths, recorded actions and complete coverage; score the completed test with the pinned Math-Verify grader. Retain recorded timing including policy execution. Save the results beside the paired records. This experiment addresses transfer of the frozen controller against one specified random policy on this MATH-500 sample.
