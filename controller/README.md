# VoC controller — planned, not implemented

Train a lightweight, uncertainty-calibrated controller on state features
available at the decision point and remaining budget. Use repeated paired
rollout outcomes as offline labels.

Estimate cost-sensitive action values and combine value regression with
within-prefix action ranking. Specify calibration and uncertainty handling
before interpreting value predictions.

The planned action set is STOP / CONTINUE / VERIFY / RESTART. Implement
STOP/CONTINUE first, then the other two actions; VERIFY requires an
eligibility mask for meaningful executable checks.

Ground truth and future rollout outcomes must never be controller inputs
at deployment. Keep prefixes from the same original problem in one split.
No model implementation, fitted parameters, or results are provided.
