# Reproduce the actual reasoning-budget follow-ups

CPU workflow prepared before unblinding. PilotA has finished and its choices
are sealed; expandedB is still running. Commands below apply after the completed
archives, audits and choice seals have been published. They do not start a VM.
A/B remain separate studies, with separate models and held-out questions.

## Environment and immutable inputs

Run from the repository root on `panfeng-jiang`. Install the CPU dependencies:

```bash
python3 -m venv outputs/reproduce-budget-env
source outputs/reproduce-budget-env/bin/activate
python -m pip install -e '.[analysis,controller]'
```

Analysis development used Python3.13.2, NumPy2.5.4, Matplotlib3.11.2 and
PyArrow23.0.1. Generated analysis/figure provenance records the versions actually
used. CPU model reproduction allows1e-8 floating-point difference while requiring
identical semantic structure and saved decisions; a seed does not imply bitwise
GPU generation across hardware or software versions.

Use official GSM8K revision `740312add88f781978c0658806c59bc2815b9866`, main
configuration: `main/train-00000-of-00001.parquet` and
`main/test-00000-of-00001.parquet`. Put these at
`outputs/pinned-gsm8k/train.parquet` and `test.parquet`. The required SHA-256s are:

| Split | SHA-256 |
| --- | --- |
| train | ea82612ea9582142387730c793eb67d3b12849002bc0b7fa6f8efafa7351419d |
| test | ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59 |

The auditor requires these exact files, rather than trusting copied gold alone.
It also checks the frozen inference package6942cb5a…, exact deployed trainer/trial
source snapshots, registered cohorts and the actual pushed choice-seal commit.
Keep all archived JSON/JSONL bytes unchanged. Private cloud/billing records stay
outside Git; sanitized allocation summaries and archive hashes are public here.

## Staged export and pre-unblinding seals

`scripts/import_budget_archive.py` supports three stages: training labels/models
only; also saved test states/choices; finally all raw outcomes. Unsafe/duplicate
archive members and any changed existing raw bytes fail. Use a new study folder;
a prior stage's frozen files are checked, not overwritten.

The pilotA deployed source is2421938176a69356693f034d1d9fca89a5baa3c1;
studyB source is4ef05a939b5326de9baa3baf43ed09d913e680c0. The former trainer must
remain separate because the latter adds matched-data budget-blind fitting.
PilotA choices/models were pushed in c5a458f before its outcomes were extracted.
B's actual seal commit is recorded in its finalAUDIT.json. NoA test scores were
used to design/tuneB, and The workflow keepsA blind untilB's model/plan freeze.

For example, import a downloadedB archive's choices **before** its outcomes:

```bash
python -m scripts.import_budget_archive \
  --archive outputs/budget-large-results.tar.gz \
  --destination artifacts/budget-large-20261109 \
  --run-prefix outputs/budget-large-001 \
  --source-commit 4ef05a939b5326de9baa3baf43ed09d913e680c0 \
  --stage choices
```

Commit/push models, selection, plans/config/data, snapshots and complete saved
choices before full import or reading held-out results. These source instructions
are the collection workflow, not a requirement to generate/pay for new rollouts
when reproducing an already published CPU analysis.

## Read-only integrity and CPU refits

Choose absent output paths. TheA command checks all training labels, full raw
costs, official grading, model selection and saved choices. It uses the originalA
trainer snapshot, rather than the laterB trainer:

```bash
python -m scripts.audit_budget_trial \
  --study artifacts/budget-sweep-20261109/run \
  --trainer artifacts/budget-sweep-20261109/training_source.py \
  --seal-commit c5a458f \
  --official-train outputs/pinned-gsm8k/train.parquet \
  --official-test outputs/pinned-gsm8k/test.parquet \
  --output outputs/budget-pilot-integrity-reproduced.json
```

ForB, read the actual stable commit hash from its published integrity report.
The audit verifies those committed file bytes independently, then refits both
models on old200 + new100 + pilotA train20. It does not fit onA/B test labels.

```bash
voc_budget_root=artifacts/budget-large-20261109
voc_budget_seal=$(python -c 'import json; print(json.load(open("artifacts/budget-large-20261109/AUDIT.json"))["pre_unblinding_commit"])')
python -m scripts.audit_budget_trial \
  --study "$voc_budget_root/run" \
  --trainer "$voc_budget_root/training_source.py" \
  --seal-commit "$voc_budget_seal" \
  --additional-collection artifacts/budget-sweep-20261109/run/training20 \
  --official-train outputs/pinned-gsm8k/train.parquet \
  --official-test outputs/pinned-gsm8k/test.parquet \
  --output outputs/budget-large-integrity-reproduced.json
```

Every expected budget/repeat must be present. Runtime/checkpoint failures make
a run incomplete; wrong/invalid/premature-EOS answers remain failures in the
denominator. Token, call and timing ledgers are checked. The oldschema1 mutable
prefix-log field is handled as documented in the analysis methods; raw files
are never repaired or rewritten.

## Statistics, diagnostics and vector figures

Using theB example, with the freshly reproduced audit:

```bash
python -m scripts.analyze_budget_trial \
  --study "$voc_budget_root/run" \
  --audit outputs/budget-large-integrity-reproduced.json \
  --output outputs/budget-large-analysis-reproduced
python -m scripts.diagnose_budget_values \
  --study "$voc_budget_root/run" \
  --audit outputs/budget-large-integrity-reproduced.json \
  --output outputs/budget-large-values-reproduced.json
python -m scripts.plot_budget_trial \
  --analysis outputs/budget-large-analysis-reproduced/analysis.json \
  --output outputs/budget-large-figures-reproduced
```

Change study/audit/output paths forA; never combineA/B as one new endpoint.
All32/56 frozen policies and pointwise intervals are exported, including
coincident, dominated, negative and infeasible-reference cases. Two repeats
are averaged within question before20000 shared question-bootstrap draws.
The primary comparison is VoCcap1536λ.1 versusFixed512. Every plotted total loss
uses the same evaluation weight.1, independent of deploymentλ.

Generated tokens charge one prefix plus the selected action and complete answer;
solo latency additionally counts controllerCPU time. The experiment's cost of
generating every counterfactual branch is an offline acquisition cost, separate
from deploying a policy that selects one branch. Training batch timings cannot
serve as per-query deployment latency. Startup, idle, CPU fitting and result
copy time still count toward the cloud allocation guard.

PNG300dpi, PDF and editableSVG views show actual operating points. The dashed
fixed-rule mixture reference is an empirical expected-performance envelope,
not a newly sampled observation. No fittedU, smoothed trajectory, jitter or
synthetic concept curve is used. Calibration/ranking/oracle diagnostics are
descriptive and cannot select a new winner on the held-out scores. See
[BUDGET_ANALYSIS_METHODS.md](BUDGET_ANALYSIS_METHODS.md) for full estimands and
[BUDGET_LARGE_PROTOCOL.md](BUDGET_LARGE_PROTOCOL.md) for the cumulativeUSD30 guard.
