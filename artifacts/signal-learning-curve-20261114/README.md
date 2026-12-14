# Training-only learning curve

Exploratory diagnostic on development-exposed training questions. Uses 64, 128, 256, and all outer-training questions (426/427) in nested subsets of six question folds. No validation data or new GPU inference. The fixed hidden model improves MSE by only 0.0264% at the largest size, with zero utility difference. Forest alternatives do not improve the constant baseline. These data do not justify a prediction that a larger acquisition will yield useful signal.

The estimated repeated-label noise contribution is 0.04172770 MSE; subtracting the same held-out noise estimate from two forecasts does not alter their paired risk difference. Full fold rosters and per-question outcomes are retained.
