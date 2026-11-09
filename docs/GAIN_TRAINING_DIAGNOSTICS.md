# Paired training-label noise — pre-unblinding diagnostic

This is a descriptive analysis of the completed 100 training/calibration
questions and their 1292 rollouts, performed before opening any held-out
action outcomes. Each eligible action has four repeats. It does not change
the frozen controllers, select a new policy, or estimate test performance.

## Does the shared seed reduce action-contrast variance?

For each saved prefix and action, define `D_r = U_r(action) − U_r(Stop)`.
With `n` paired repeats, estimate the variance of the mean contrast as
`sample_var(D)/n`. The hypothetical independent-action reference is
`(sample_var(U_action) + sample_var(U_Stop))/n`. Their difference is
`−2 × sample_cov(U_action, U_Stop)/n`.

These are within-prefix sample estimates. The independent reference uses
observed marginal variances; no independent-action experiment was generated.
We average variances equally across eligible questions, then take their ratio.
A ratio below one is consistent with variance reduction under this observed
coupling. Four observations per action give noisy variance estimates, so the
ratios are not population guarantees or tests of significance.

| Action versus Stop | Eligible questions | Correctness variance ratio | λ=.1 token-utility variance ratio |
| --- | ---: | ---: | ---: |
| Continue | 100 | 1.041 | 1.047 |
| Restart | 100 | 0.930 | 0.931 |
| Verify | 23 | 1.000 | 1.000 |

The result does **not** support a general claim that matching the random seed
substantially reduces label variance. The effect depends on the action and
observed covariance. Exact-prefix matching still defines the same decision
state, but that is a different justification from a common-random-number
variance improvement. Repeating noisy outcomes remains important.

The full [training-only diagnostic JSON](../artifacts/gain-study-20261109/TRAINING_PAIRED_NOISE.json)
also separates the 70 fit and 30 calibration questions, and reports generated
token contrasts. Verify statistics apply only to its eligible subset; they
must not be compared directly with all-question Continue statistics as though
the subsets had equal difficulty.

## Reproduction and interpretation

```bash
python -m scripts.diagnose_paired_training \
  --input artifacts/gain-study-20261109/run/collection100-r4 \
  --penalty .1 --output outputs/training-paired-noise-reproduction.json
```

The command verifies a complete collection and paired seeds, records source
and input hashes, and refuses a `compare` manifest **before opening any outcome
file**. Two tests check both positive/negative covariance behavior and that
held-out comparisons are rejected without needing outcome files.

Token utility uses `correct − .1 × action_generated_tokens/1024`. The shared
prefix cancels in the contrast. Inference figures later charge that prefix
once and retain complete controller/tool overhead under their stated cost
axes. This training diagnostic is neither an inference frontier nor a claim
that a new controller outperforms another. It motivates testing rollout
allocation and repeat count explicitly on fresh data.
