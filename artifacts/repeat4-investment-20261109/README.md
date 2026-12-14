# Same-prefix training-repeat investment

The original 20 GSM8K training/calibration questions and exact saved prefixes are
reused. Repeat 2 and 3 add 130 rollouts / 69,764 generated tokens; original repeat
0 and 1 are retained. There are 260 total rollouts / 144,342 tokens including
the once-generated prefixes. Fit remains 13 training and 7 calibration questions.

`collection/` contains training data, `controller/` the fixed λ=0.1 artifact and
diagnostics, and `secondary_choices/` the 30 test actions sealed without opening
test rollout/summary files. The model and choice hashes match the
[pre-unblinding registry](../compare30-20261109/sealed_registry.json).

The model uses unchanged fitting/intervention code and hyperparameters. This
experiment changes repeat count, not problem diversity. CPU fitting took .572s;
label collection took 50.31 minutes on one T4. All rows completed normally.
See [the complete study report](../../docs/TRADEOFF_TEST30_RESULTS.md) for outcomes,
uncertainty, original-scoring defects and separately labeled sensitivity analysis.

`SHA256SUMS` covers every file here except itself. No new base-LLM fine-tuning was
performed and no test outcomes were used for fitting or policy choice.
