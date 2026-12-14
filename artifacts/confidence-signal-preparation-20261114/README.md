# Frozen next-token confidence diagnostic

Training-only CPU preparation. Reuses audited 512-question training actions and exact-prefix hidden states. No new generation, GPU forwards or validation labels are required.

Eight next-token statistics are projected from the pinned tied output head and combined with numeric prefix features. They are not calibrated answer-correctness probabilities. Seven candidates use grouped nested cross-validation and a constant fallback. The original acquisition and screen remain unchanged.

The training gate requires at least 5% gain-MSE improvement and positive utility relative to the constant. Even if it passes, a newly reserved validation bank is required; the existing validation set cannot select these models. Five checks cover feature statistics, label/alignment boundaries and serialized nested-fit replay.

No model results have been produced by this preparation. GPU expansion is not authorized by this file.
