# Reproducing the frozen gain/cost analysis

This guide covers CPU analysis of the 2026-11-09 study. It does not start a
cloud instance. The raw primary endpoint has 50 questions. The additional
100 questions and any pooled 150-question result are supplementary; they do
not replace that endpoint. Follow [the protocol](GAIN_STUDY_PROTOCOL.md) for
generation settings and the timing-only supplementary selection rule.

## Environment and immutable inputs

Run from the repository root, on the `panfeng-jiang` branch. Python 3.11 is
recommended. Install the analysis dependencies in a separate environment:

```bash
python3.11 -m venv outputs/reproduce-gain-env
source outputs/reproduce-gain-env/bin/activate
python -m pip install -e '.[analysis,controller]'
```

GPU generation used the archived environment versions, rather than the broad
installation ranges above. The frozen solver is Qwen3-0.6B revision
`c1899de289a04d12100db370d81485cdf75e47ca`. Official GSM8K gold must come from
revision `740312add88f781978c0658806c59bc2815b9866`, main configuration,
`main/train-00000-of-00001.parquet` and `main/test-00000-of-00001.parquet`.
Place these at `outputs/pinned-gsm8k/train.parquet` and `test.parquet`, or
change the audit arguments. The saved integrity reports record their SHA-256.
Copied gold in a rollout is insufficient for the independent grading audit.

Keep raw JSONL, manifests, saved model bytes and original cloud summaries
unchanged. The canonical executed Python-package SHA-256 is
`6942cb5a2ed975e819e4248862a4373b5b727017eaee0f283d173a10a508dfe7`.
Source, policy and cohort seals distinguish this from later analysis commits.
Private full instance and billing records are excluded from the repository.

## Before unblinding

The original raw archive can be downloaded and hashed without inspecting its
outcomes. Extract only `comparison/manifest.json` and `comparison/states.jsonl`
when sealing the two secondary ablations. Neither `rollouts.jsonl` nor
`summary.json` may be present in that directory at sealing time. The states
include causal prefixes and previously saved decisions, not their action
outcomes.

For each primary/supplementary cohort, run the following for both
`CountsOnly` and `NoVerify`, replacing the example cohort paths as needed:

```bash
python -m scripts.gain_ablations seal \
  --comparison artifacts/gain-study-20261109/run/comparison \
  --model artifacts/gain-study-20261109/ablation-models/CountsOnly.json \
  --output artifacts/gain-study-20261109/ablation-choices/primary/CountsOnly
```

Commit and push the choice files, their manifests and SHA registry before
extracting or opening any action outcomes. Preserve the archive download hash
and the real seal commit. Re-running the command into an existing seal is not
the workflow. These are supplementary offline ablations, not additional
online generations. Their locally measured dispatch times are not VM latency.

## After all choices are sealed and generation has ended

The following paths are the final archive layout. They are populated in the completed archive; all choices were pushed in
`fc313e800cb2b2198dd18323e497cd82c70a2cc4` before outcome inspection.
The commands intentionally fail on missing/incomplete data.

```bash
study=artifacts/gain-study-20261109
primary="$study/run"
supplement="$study/supplementary-run"
package_sha=6942cb5a2ed975e819e4248862a4373b5b727017eaee0f283d173a10a508dfe7

python -m scripts.audit_gain_study \
  --study "$primary" --training "$primary/collection100-r4" \
  --train-parquet outputs/pinned-gsm8k/train.parquet \
  --test-parquet outputs/pinned-gsm8k/test.parquet \
  --expected-source-sha256 "$package_sha" \
  --output outputs/primary-integrity-reproduction.json

python -m scripts.audit_gain_study \
  --study "$supplement" --training "$primary/collection100-r4" \
  --train-parquet outputs/pinned-gsm8k/train.parquet \
  --test-parquet outputs/pinned-gsm8k/test.parquet \
  --expected-source-sha256 "$package_sha" \
  --output outputs/supplementary-integrity-reproduction.json
```

The audit independently reproduces grading, token counts, paired seeds,
question membership, model/config seals, all saved lightweight-controller
actions and their predictions. It keeps repeated rollouts grouped by question.
Read-only diagnostics can then be regenerated without fitting on test labels:

```bash
python -m scripts.diagnose_gain_study \
  --input "$primary/comparison" --models "$primary/models" \
  --output outputs/primary-value-diagnostics.json
python -m scripts.diagnose_gain_study \
  --input "$supplement/comparison" --models "$supplement/models" \
  --output outputs/supplementary-value-diagnostics.json
```

## Curves and matched comparisons

Use **analysis copies** because summary regeneration writes `summary.json`.
Choose new output directories; the plotter preserves previous results by
refusing an existing destination.

```bash
cp -R "$primary/comparison" outputs/gain-primary-analysis-copy
cp -R "$supplement/comparison" outputs/gain-supplementary-analysis-copy
python -m scripts.plot_gain_study \
  --input outputs/gain-primary-analysis-copy \
  --output outputs/gain-primary-figures --role primary
python -m scripts.plot_gain_study \
  --input outputs/gain-supplementary-analysis-copy \
  --output outputs/gain-supplementary-figures --role supplementary

python -m scripts.pool_gain_comparisons \
  --primary "$primary/comparison" \
  --supplementary "$supplement/comparison" \
  --output outputs/gain-pooled-supplementary
python -m scripts.plot_gain_study \
  --input outputs/gain-pooled-supplementary \
  --output outputs/gain-pooled-figures
```

Each plot run writes all 24 policy means, a detailed analysis JSON and three
PNG/PDF/SVG figures: generated-token frontier with same-budget accuracy gap,
solo-latency frontier with the same gap, and costs at 60/70/80% accuracy.
The joint question bootstrap uses 20,000 draws and seed 42. Original repeat
outcomes are averaged within question before resampling. Mixture weights are
estimated from the test sample and are exploratory, not a separately frozen
online policy. Infeasible targets are N/A; intervals are suppressed if any
resample is infeasible, with feasibility fractions recorded in the JSON.

The primary policy is fixed at λ=.1. Preserve every λ point and all baseline
families, even when they are dominated. The primary paired utility intervals,
matched-budget gaps and same-quality costs answer different questions; a
positive utility difference does not imply equal-quality savings.

## Secondary ablation replay

Use the actual pushed commit containing **both cohorts'** choice seals,
before outcome inspection: `seal_commit=fc313e800cb2b2198dd18323e497cd82c70a2cc4`.
For the pooled replay:

```bash
python -m scripts.analyze_gain_ablations \
  --comparisons "$primary/comparison" "$supplement/comparison" \
  --sealed "$study/ablation-choices/primary/CountsOnly" \
           "$study/ablation-choices/primary/NoVerify" \
           "$study/ablation-choices/supplementary/CountsOnly" \
           "$study/ablation-choices/supplementary/NoVerify" \
  --model-registry "$study/ablation-models/registry.json" \
  --seal-commit "$seal_commit" --role pooled-supplementary \
  --output outputs/gain-pooled-ablation-reproduction.json
```

For a separate cohort, supply only its comparison and two corresponding seal
directories, and use `--role primary` or `--role supplementary`. All outputs
remain supplementary offline ablation evidence. They report full generated
tokens and accuracy; local CPU timings are recorded separately.

## Expense and scope

Inference plots charge the shared checkpoint once, the chosen action, tool and
eligibility time, and complete controller overhead. Offline generation of all
counterfactual alternatives is training/evaluation expense, not deployment
cost. Training acquisition, CPU fitting, model loading, provisioning, failed
attempts and retained boot disks are reported separately. Cloud invoices lag;
the conservative runtime ledger is not a real-time billing guarantee.

This is a single-checkpoint, single-remaining-budget GSM8K experiment on one
small backbone. Neither the 24 points nor the supplementary ablations amount
to a comparison against every LLM or a reproduction of a full metacognitive
tree search. More backbones, MATH-500, multi-step/budget evaluation and a
counterfactual-supervision ablation are separate follow-ups.
