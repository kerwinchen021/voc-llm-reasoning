# Reproducing the measured money/time study

This is the separate resource development benchmark, not the B150 primary test.
The complete choices were pushed in `f7bc35840c4fb14f40fd31be3a6e64a077292910`.
The collection source is frozen in `c723f53`; model revisions, question cohorts,
and the elapsed-time selection rules are in
[the protocol](MEASURED_COST_LATENCY_PROTOCOL.md).

The analysis uses the original batch bytes. GPU dollars are allocated GPU seconds
times the verified regional rate, divided by the number of requests. Response
time is the actual time until each request completes; it is never divided by
batch size. Setup, model loading, idle time, transfer and storage belong to the
session ledger, not the warm-service cost of a request.

## Evidence and choice seal

The final `artifacts/resource-study-20261110/CHOICES_RECEIPT.json` identifies all
included pilot/extension directories and their manifest/state hashes. Its Git
commit must precede opening the batch outcomes. The integrity audit records that
choice commit, the execution source, frozen controllers, official grading,
complete token accounting and independently checked price snapshot.
`prefix_diagnostics` compares exact prompt/reasoning token IDs within each
backbone, including pairwise configuration agreement. Different prefixes are
reported and retained; they are not filtered to improve a comparison.

Use the full choice commit recorded in `INTEGRITY_AUDIT.json`; do not substitute
a later results commit. Price reconciliation retains both pre- and post-session
snapshots. Comparisons use the common `E_BEFORE` resource rates; these are
reference resource estimates before credits and taxes, not an invoice.

## CPU analysis

Run from the repository root with the project dependencies, NumPy, SciPy,
Matplotlib and PyArrow installed. The pinned official GSM8K train Parquet file
must match the SHA256 in the registered cohort manifest. No GPU or new model
generation is needed to reproduce the audit and figures.

```sh
python -m pip install -e '.[analysis,controller]'
```

Official GSM8K gold uses revision
`740312add88f781978c0658806c59bc2815b9866`, main configuration,
`main/train-00000-of-00001.parquet`. Its expected SHA256 is
`ea82612ea9582142387730c793eb67d3b12849002bc0b7fa6f8efafa7351419d`.
Place it at `outputs/pinned-gsm8k/train.parquet`; the independent audit rejects
different bytes. See the [environment/input guide](GAIN_STUDY_REPRODUCIBILITY.md#environment-and-immutable-inputs).

The following rebuilds the integrity audit in a new directory. It expects the
completed raw archive, choices and original audit to be present in the checkout;
it never replaces the recorded files.

```sh
python - <<'PY'
import json
from pathlib import Path
import subprocess
import sys

root = Path('artifacts/resource-study-20261110')
receipt = json.loads((root / 'CHOICES_RECEIPT.json').read_text())
recorded = json.loads((root / 'INTEGRITY_AUDIT.json').read_text())
output = Path('outputs/reproduce-resource-study')
output.mkdir(parents=True, exist_ok=False)
subprocess.run([
    sys.executable, '-m', 'scripts.audit_cost_latency',
    '--runs', *receipt['runs'],
    '--original-model', 'artifacts/budget-large-20261109/run/controller.json',
    '--secondary-model', 'artifacts/full-budget-selection-20261109/controller.json',
    '--choice-commit', recorded['choice_seal_commit'],
    '--official-train', 'outputs/pinned-gsm8k/train.parquet',
    '--price-snapshot', 'artifacts/resource-prices-20261110/E_BEFORE.json',
    '--machine-record', 'artifacts/resource-prices-20261110/machine-type.json',
    '--output', str(output / 'INTEGRITY_AUDIT.json'),
], check=True)
PY

python -m scripts.plot_resource_envelopes \
  --audit outputs/reproduce-resource-study/INTEGRITY_AUDIT.json \
  --output outputs/reproduce-resource-study/envelopes

python -m scripts.plot_resource_comparisons \
  --audit outputs/reproduce-resource-study/INTEGRITY_AUDIT.json \
  --output outputs/reproduce-resource-study/controlled-comparisons

python -m scripts.compare_resource_configurations \
  --audit outputs/reproduce-resource-study/INTEGRITY_AUDIT.json \
  --output outputs/reproduce-resource-study/PURE_CONFIGURATION_CONTRASTS.json
```

Compare the configuration metrics, LP weights and curve values rather than PDF
byte hashes: font/library metadata can differ between environments. Figure
source hashes and the actual delivered image hashes are retained in the reports.
Output directories must be new so that reproduction cannot overwrite evidence.

## Reading the figures

- `envelopes/measurements.csv`: every actual configuration, resource cost,
  request latency, tokens and pointwise Wilson accuracy interval.
- `envelopes/measured-cost-accuracy`: measured configurations only; the red steps
  choose actual configurations under a resource cap.
- `envelopes/resource-envelopes`: blue GPU-budget envelopes in tokens–accuracy
  coordinates, with two response-time caps. Red peaks are sample-optimal
  expected mixtures. Teal VoC markers are actual trained-controller measurements.
- `controlled-comparisons/equal-accuracy`: money and time needed for the same
  target accuracy, retaining unreachable targets.
- `controlled-comparisons/equal-resources`: accuracy under the same GPU-dollar
  or response-time budget, including the measured baseline families.
- `controlled-comparisons/joint-resources`: the joint dollar/time surface for
  the same 0.6B backbone; `joint-resources-all-backbones` also includes the other
  measured backbones. The third panel shows the candidate-minus-baseline gap.

Curve interiors are expected input-independent mixtures of already measured
configurations, selected descriptively on this small development sample. They
assume warm serving pools with zero model-switch/loading/idle overhead. They
are neither extra measured models nor an independently validated routing agent.
There is no fitted preference loss, forced U shape or inferred scaling law.

The configuration count is larger than the independent question count. One
repeat and few independent batch blocks do not support precise cost/time
confidence bands or a broad superiority claim. B150 and its paired uncertainty
remain the primary evidence about the learned controller.


The delivered results are in [the complete report](MEASURED_COST_LATENCY_RESULTS.md).
Equal-resource/quality plots use logarithmic resource axes. Joint grids retain
all measured resource coordinates plus geometric budget samples. These display
changes do not change any configuration metric, direct contrast or tokens–accuracy
LP envelope; FIGURE_VALIDATION.json records the checks.
