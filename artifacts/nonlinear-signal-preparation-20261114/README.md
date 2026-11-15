# Prospective training-only nonlinear diagnostics

This is a separate CPU development plan prepared before the complete 512-question
acquisition and its 128-question validation results were inspected. It does not
replace or amend the frozen first signal-scale experiment.

Seven candidates combine a constant, two regularized linear references, two
RBF kernel models, and two shallow/minimum-leaf random forests. The protocol
freezes their settings and implementation hash. All candidates predict the same
paired joint correctness outcomes and full-output token costs. The fixed token
price remains 0.15 per 1,024 tokens.

Six outer question folds and four inner folds separate candidate choice from
training diagnostics. Scaling and nonlinear fitting use only the current fit
fold. Existing validation outcomes are not opened by the fitting program.
All heads serialize as inspectable JSON; prediction requires no pickle loading.

Expansion still requires at least 5% gain-MSE improvement over the constant and
positive utility in nested training folds, followed by a separately frozen,
fresh validation acquisition within the current development allowance. A
training-only improvement is not held-out confirmation. No new GPU run or
method result is authorized or claimed by this preparation artifact.

Run only after the original acquisition has completed and is backed up:

```sh
python -m scripts.fit_nonlinear_diagnostic --source ORIGINAL_RAW_DIRECTORY \
  --output NEW_LOCAL_DIAGNOSTIC_DIRECTORY
```

The fitting program verifies training rosters, repeats, exact-prefix seals,
source hashes, random streams, aliases and full-output accounting first. It
preserves existing output paths. The original first-screen results and every
negative diagnostic remain part of the record.
