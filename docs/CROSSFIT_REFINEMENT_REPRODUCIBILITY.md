# Reproduce the separately registered Crossfit refinement

This follows [the frozen protocol](CROSSFIT_REFINEMENT_PROTOCOL.md). The old
150 test outcomes motivated the method change and remain the original study;
they do not supply fitting labels to the new controller. A follow-up pilot is
conditional, and training-CV plots must not be presented as new test results.

## Training collection and CPU refit

Use the analysis environment described in
[the original reproduction guide](GAIN_STUDY_REPRODUCIBILITY.md), including
NumPy, PyArrow and Matplotlib. The collection command needs the separately
frozen GPU environment. Collection is already budget guarded by the cloud
launcher; do not rerun it by default just to reproduce the CPU controller.

After the completed archive is saved under
`artifacts/crossfit-refinement-20261109/run`, the following commands read the
saved training sources and write new analysis files. Keep raw bytes unchanged.

```bash
python -m scripts.audit_crossfit_training \
  --inputs artifacts/gain-study-20261109/run/collection100-r4 \
           artifacts/crossfit-refinement-20261109/run/collection100-r4 \
  --artifacts artifacts/crossfit-refinement-20261109/run/crossfit \
  --official-train outputs/pinned-gsm8k/train.parquet \
  --expected-source-sha256 6942cb5a2ed975e819e4248862a4373b5b727017eaee0f283d173a10a508dfe7 \
  --output outputs/crossfit-training-audit-reproduced.json

python -m scripts.plot_crossfit_development \
  --input artifacts/crossfit-refinement-20261109/run/crossfit/nested-cv.json \
  --audit outputs/crossfit-training-audit-reproduced.json \
  --training artifacts/gain-study-20261109/run/collection100-r4 \
             artifacts/crossfit-refinement-20261109/run/collection100-r4 \
  --font-path '/System/Library/Fonts/Supplemental/Arial Unicode.ttf' \
  --output outputs/crossfit-development-reproduced
```

Both output destinations must be absent. The Chinese font is an installed macOS
font; omit `--font-path` for the English view on another platform. PNG, PDF and
SVG figures are accompanied by source/audit hashes.

The audit rechecks complete action rollouts against pinned official training
gold, token counts and inference source. It verifies disjoint outer folds and
six prices with identical encoder, heads and success penalties. It reruns the
whole CPU procedure, requiring identical choices/configurations and no more
than1e-9 floating-point difference in models, selection and CV statistics.
It does not load independent test rollouts or summaries. The 90th-percentile
success offsets remain heuristic penalties, not calibrated utility intervals.

## If the pilot gate fails

Archive the negative gate, models, selection grid, outer-CV decisions and all
training data. Report the full six-price development curve with its explicit
training-CV label. Preserve the untouched reserved test bank. Do not change
the gate, switch the primary price, or spend further compute to force a pilot.

## If a pilot is completed

Before inspecting its outcomes, save model bytes, frozen registry and choice
seals on the project branch. Keep the original50 primary and150 pooled results
separate. Audit with `scripts.audit_gain_study` using both training sources,
the same official parquet files and package hash. Make an analysis copy of the
comparison directory, since summary regeneration writes to its input.

Use `scripts.plot_crossfit_pilot --input COPY --output NEW_ANALYSIS_DIRECTORY`
with optional `--font-path` for the Chinese explanation. It treats the new
Crossfit family as the candidate, the original GainCost fitted on the same
200 questions as a matched-data control, and includes all other frozen
baselines. Its figures are labeled follow-up pilot. They cannot replace the
original endpoint or establish that this controller beats all models.

## Cost and preservation

Report actual VM allocation from its start/stop timestamps, including startup,
idle, fitting and failed time. Count this against18391 prior rounded seconds
and the original28800-second ceiling; USD10 prior work and USD2 network/storage
reserves still apply. This conservative planning guard is not an invoice.
Full rollout-label generation cost is training cost. Deployment inference
cost includes checkpoint, selected action, final answer and controller/tool
overhead. Storage persists for retained boot disks after stopping the VM.
