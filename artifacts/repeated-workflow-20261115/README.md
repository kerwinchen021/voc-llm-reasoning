# Repeated fixed-plan workflow

Updated: 2026-11-15. This editable vector schematic depicts the completed
96-training / 48-validation / 96-evaluation pilot. It is not a new experiment.

The upper panel shows the exact shared prefix, four outcomes per training
action, rescue/spoil targets, and complete-token predictors. The middle ribbon
separates validation and policy freezing. The lower panel shows a single
fixed-plan choice, its seal, and the subsequent outcome-acquisition boundary.
The frozen solver is Qwen3-0.6B; actions finalize now or continue to total
reasoning caps of 256 or 384. Naturally completed prefixes alias STOP.
Action streams are independent; pairing does not promise variance reduction.

Token strips, documents and locks are schematic. No bar, color area or symbol
encodes a measured performance value. Full costs include reasoning and the
complete final answer, whose allowance is 4,096 tokens per action.

## Files and regeneration

- `repeated-fixed-plan-workflow.pdf`: vector master, 6.75 x 3.515625 inches,
  embedded fonts, no raster images.
- `repeated-fixed-plan-workflow.svg`: editable text and vector objects.
- `repeated-fixed-plan-workflow.png`: 420 dpi preview.
- `repeated-fixed-plan-workflow-reading-size.png`: 160 dpi reading-size QA.
- `LAYOUT.json`: physical size and text bounds.
- `QA.json`: font, vector and layout checks.

From the repository root, run:

```sh
python scripts/draw_repeated_workflow.py
```

The source requires Matplotlib. This version was drawn with Matplotlib 3.9.2
and Arial; DejaVu Sans is the documented fallback. The SVG does not bundle
fonts, so matching the typeface matters when editing it. The PDF embeds its
fonts for portable viewing. Text bounding checks run during regeneration.

## Evidence and previous diagram

The protocol and underlying results remain in
[`repeated-pilot-20261114/run-20261114-rtx3090`](../repeated-pilot-20261114/run-20261114-rtx3090/).
Its [`00-repeated-protocol` diagram](../repeated-pilot-20261114/run-20261114-rtx3090/figures/00-repeated-protocol.pdf)
is retained. The later 512/128 development screen and the earlier sequential
controller are separate studies, with different sample counts and purposes.
