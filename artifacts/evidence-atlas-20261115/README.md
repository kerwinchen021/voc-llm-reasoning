# Audited evidence atlas

Updated 2026-11-15. Nine editable visualizations of already completed studies.
No new model outcomes, policy fitting, smoothing, or synthetic samples are used.

The repeated pilot, prospective 512/128 development screen, and earlier
512-question sequential study remain separate. Negative findings, complete-token
costs, and the reported question-level uncertainty are retained.

| File | Visual encoding |
| --- | --- |
| 01-frozen-primary | Quality intervals and complete-token bars |
| 02-paired-differences | Paired quality/cost evidence with 95% intervals |
| 03-budget-transfer | Discrete budget-recipe matrix; tokens and accuracy in every cell |
| 04-controller-diagnostics | Training hyperparameter matrix and held-out errors |
| signal-scale-screen | 128 actual question-level differences and registered gate results |
| noise-and-paired-risk | Repeat-noise decomposition and paired prediction loss |
| matched | Frozen-recipe quality/cost intervals at each validation target |
| frontiers | Measured policy scatter and discrete mixture-derived contrasts |
| first-checkpoint | Allocation strips and the actual rescue/spoil outcome matrix |

All figures have 6.75-inch vector masters, embedded PDF fonts, editable SVG
labels, and 320-dpi PNG previews. Colors identify methods or explicitly labeled
outcome categories. Lines represent uncertainty intervals, not interpolated
trends between discrete configurations. The tile map preserves the original
question order; its palette encodes the signed mean correctness difference
across two repetitions, not invented individual samples.

Reproduce from the repository root:

```sh
python scripts/draw_evidence_atlas.py --output artifacts/evidence-atlas-20261115
```

Requires Python, NumPy and Matplotlib. Arial is used when installed, otherwise
DejaVu Sans. `PROVENANCE.json` records each source hash and generated file hash.
`PLOTTED_DATA.json` preserves the exact plotted data, and `QA.json` records
vector/font/layout verification. The published reference is a fixed visual
revision of existing evidence; no new performance claim is implied.
