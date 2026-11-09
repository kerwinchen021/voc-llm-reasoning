# Measured original-study total-loss views

All plotted values come from saved, audited rollouts. No synthetic values,
curve fitting, resampling to new outcomes or new GPU jobs are used.

- `primary/`: original50-question independent primary endpoint,336rollouts.
- `supplementary/`: original100-question supplementary cohort,642rollouts.
- `pooled/`: their150-question supplementary pool,978rollouts; never a replacement primary endpoint.

Each folder contains PNG/PDF/SVG, all24 candidate means inCSV and auditable
source/registry/analysis hashes inJSON. Evaluation uses the same registered
primary weight.1 for every policy: J=1-accuracy+.1*tokens/1024.
The plotted ordinate is100J. Dashed lines join only the four fixed rules as
reading guides; no within-policy budget response or reliable U-shape is claimed.
The primary's lowest sample mean is fixedVerify. NewCrossfit training CV is
reported separately, not as a new independent test of the latest controller.

[Full source explanation and reproduction](../../../docs/TOTAL_LOSS_VISUALIZATION.md).
