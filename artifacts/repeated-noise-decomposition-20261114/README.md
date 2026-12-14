# Repeated-label noise diagnostic

Post-hoc analysis on the already exposed 96-question pilot evaluation, with two repeats per action. This is not new independent confirmation and does not change any subsequent registered gate.

For a fixed independently fitted prediction, expected squared loss to a repeated-label mean equals true conditional forecast risk plus sampling variance divided by the repeat count. Subtracting the sample-variance estimate gives an unbiased risk estimate, which may be negative. Paired loss differences cancel the common additive noise term; repeat and action dependence remains inside each question cluster.

The estimated sampling term is 0.0703125. Numeric observed MSE is 0.07915294 versus 0.07734511 for the training-only constant. The paired difference is +0.00180783 with 95% question-bootstrap interval [-0.00454129, 0.00770804]. Noise-corrected estimates are 0.00884044 and 0.00703261. There is no established improvement over the constant. Semantic and single-repeat comparisons are retained in DIAGNOSTIC.json.

Three checks passed, including exact enumeration of all two-repeat Bernoulli outcomes and preservation of negative corrected estimates. The enumeration is a numerical sanity check, not an independent proof review.
