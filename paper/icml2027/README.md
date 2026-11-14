# ICML 2027 working manuscript

This is a complete initial research draft based on the audited 512-question paired-stopping study. It includes the negative full-baseline comparison and clearly labels future experiments. It is not a submitted paper or a claim of publication readiness.

Build from this directory:

```sh
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

`main.tex` uses anonymous ICML review mode. The private source preserves the proposal's author ordering; authors should review their contributions and final order before submission. `template/` contains the unmodified official example and style distribution, downloaded on 2026-11-14 from:

https://media.icml.cc/Conferences/ICML2027/styles/icml2027.zip

The top-level style files are unchanged copies. `figures/architecture.png` describes the implemented controller. Other figures are copies of audited results from `artifacts/paired-flip-stopping-20261113/`. The editable architecture source is `scripts/plot_icml_architecture.py`.

The compiled deliverable is copied to `output/pdf/VoC_ICML2027_working_draft.pdf`. A self-contained Overleaf upload ZIP is generated in `output/paper/`. Uploading the ZIP and recompiling in Overleaf remains pending while browser access is disabled; do not confuse a local build with an Overleaf project.

The complete future experiment plan and publishing workflow are in `docs/icml2027/`. No new GPU training has been performed as part of this manuscript setup.
