# Lightweight VoC controller

Implementation: `voc_controller/model.py`, `evaluate.py`, `__main__.py`.

Run `python -m voc_controller train --input outputs/pilot-001 --output outputs/controller-pilot-001`.
CPU-only linear action-value ensemble uses value regression and within-prefix
ranking. Problem-grouped fitting and validation residual calibration precede
conservative action selection using calibrated action-minus-STOP advantages.
Ranking gradients are downweighted for noisy sampled value gaps. Training
reports include action coverage and paired-target diagnostics. Training supports VERIFY, budget-feature and
unpaired-label ablations. No real weights or experimental results are shipped.

Online evaluation currently makes one decision and then finalizes; it does not
implement recursive multi-step control. See [progress and commands](../docs/PANFENG_PROGRESS.md).
