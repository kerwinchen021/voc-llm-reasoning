# Reproducing the frozen batch-aware study

The successful GPU generator revision is
`e5dbb2127b801567e4c16aab876602b3333c98d4`. Later commits add import, audit,
resumption and figure orchestration without changing the executed generator.
The original source bundle, controller freeze, training audit, complete timing
audit and allocation closeouts are under `artifacts/global-gpu-study-20261110/`.
The independent64-question evaluation is complete:3776 requests/608 batches,
zero runtime errors, all3776 official grades and causal/resource checks passed.
Its pushed choice seal is `ef7e2d1dcf2e18ef35174c8bc04ea50eaf0bc4a6`.
Use this SHA wherever `CHOICE_SHA` appears below. The final raw archive SHA is
`88777e38c8e5cd1490a986377d7b14722bdb5369c33981568277adc3bbd56693`.
Six figure sets and four comparison CSV tables are published with source proofs.

Use Python 3.10 or later and the project's analysis dependencies:

```sh
python3 -m venv outputs/reproduce-env
outputs/reproduce-env/bin/python -m pip install -e '.[analysis,controller]'
outputs/reproduce-env/bin/python -m unittest discover -s tests
```

The data audit also needs the pinned official GSM8K train parquet whose SHA is
recorded in `examples/cohorts/batch-voc-20261110/manifest.json`. The test bank is
question-held-out from that train split; it is not the official test leaderboard.
Keep historical, training-side and independent findings separate.

## CPU-only reconstruction of the controller

The completed local reconstruction passed: maximum model-field difference
`7.46e-14` and training-diagnostic difference `7.11e-15`, despite different
NumPy/SciPy versions. See `CPU_FIT_REPRODUCTION.json`. The original frozen model
is unchanged; no extra GPU inference or independent outcomes were used.

All feature vectors, paired action outcomes and resource contexts are saved.
No GPU, model download or new rollout is needed to fit from this evidence:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
outputs/reproduce-env/bin/python -m scripts.batch_value \
  --package artifacts/global-gpu-study-20261110/run/training \
  --old-training artifacts/batch-voc-20261110/old-training-items.json \
  --output outputs/reproduced-global-controller \
  --gpu-rate 0.6909216
```

Choose a new output directory: the fitter refuses to overwrite an existing fit.
Compare model fields numerically with the frozen `run/model/controller.json`;
floating-point differences across BLAS/library versions need not produce the
same JSON bytes. Input-path strings and library versions in the reproduction
report describe the reproduction environment. Never replace the frozen model
or the GPU run's raw data with reconstructed files.

## Import and seal before opening independent outcomes

The successful archive stays opaque until its causal-choice files have been
imported, committed and pushed on `panfeng-jiang`:

```sh
outputs/reproduce-env/bin/python -m scripts.import_batch_archive \
  --archive /absolute/path/to/results.tar.gz \
  --destination artifacts/global-gpu-study-20261110 \
  --source-commit e5dbb2127b801567e4c16aab876602b3333c98d4 --stage choices
```

After pushing that stage, record its commit SHA and repeat the command with
`--stage full --choice-commit CHOICE_SHA`. The importer checks the pushed seal
and refuses to replace different existing raw bytes. The optional
`FROZEN_RESUME.json` preserves the successful initial training-only closure,
unchanged model/source hashes, runtime-only sample-size decision and the new
cumulative budget before any independent generation. Resumption does not reset
the USD45 authorization.

## Completed independent audit, analysis and figures

These commands require the actual completed independent archive and pushed seal;
they must not be run against the development preview as a substitute:

```sh
outputs/reproduce-env/bin/python -m scripts.audit_batch_study \
  --root artifacts/global-gpu-study-20261110/run \
  --choice-commit CHOICE_SHA \
  --official-train outputs/pinned-gsm8k/train.parquet \
  --price-snapshot artifacts/global-gpu-study-20261110/PRICE_BEFORE.json \
  --machine-record artifacts/global-gpu-study-20261110/ACTIVE_MACHINE.json \
  --output outputs/reproduced-global-audit.json
outputs/reproduce-env/bin/python -m scripts.analyze_batch_tradeoff \
  --audit outputs/reproduced-global-audit.json \
  --root artifacts/global-gpu-study-20261110/run \
  --output outputs/reproduced-global-analysis.json --samples 10000
outputs/reproduce-env/bin/python -m scripts.plot_batch_tradeoff \
  --analysis outputs/reproduced-global-analysis.json \
  --output outputs/reproduced-global-figures
outputs/reproduce-env/bin/python -m scripts.export_batch_tables \
  --analysis outputs/reproduced-global-analysis.json \
  --audit outputs/reproduced-global-audit.json \
  --output outputs/reproduced-global-tables
```

The audit reproduces grades, all action decisions, exact request prefixes/seeds,
generated-token ledgers, feature hashes, configuration order and physical
resource measurements. Analysis resamples the same eight-question blocks across
all 59 configurations. Infeasible targets and negative savings remain visible.
Joint-cap table comparisons at the predeclared primary and Fixed512 reference
caps also use10,000 paired draws; both resource caps move with their reference
within each draw. The numerical optimizer is shared with the contour plot,
checked against an analytic two-constraint optimum and dollar-unit rescaling.
Dense contour regions have no simultaneous confidence guarantee.
The table exporter converts GPU dollars per question to explicitly labeled
dollars per1,000 questions, preserves all unreachable targets and includes
interval bounds and reachability columns. The summary does not discard negative
effects. Its source/input/file hashes are in `TABLE_PROVENANCE.json`.

Three main figures compare equal accuracy, equal resources, and joint dollar /
mean-latency caps. Every marker is a real measured policy. Lines and blue
contours are conditional expected-mixture envelopes of those policies, not extra
observations. Red/dashed paths optimize accuracy as both caps scale together
relative to Fixed512/batch8, then minimize resources among accuracy-optimal
mixtures. Smooth supplementary slice fits have bounded range and independent
fit diagnostics; they never determine advantage estimates or force a U shape.

GPU dollars per question use the measured allocated batch wall divided by all
queries and the verified GPU rate. Request response time is never divided by
batch size. Shared prefix generation, fresh semantic features and controller
work are inside the measurement window. Full VM catalog cost, training, model
loading, idle, storage and network are separately accounted experiment costs.
Conservative cumulative planning is not a verified invoice or coupon balance.
