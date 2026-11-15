# Frozen trajectory representation screen

Completed GPU extraction on 2026-11-15 at 07:54 UTC, followed by local training at 07:56 UTC. This is training-only development on the exact 512 previously audited prefixes. No new answers or validation observations were generated.

The five feature blocks are last token, reasoning-prefix mean, within-prefix half change, middle-layer mean, and final-minus-middle mean. All original last-token features replay exactly (maximum absolute error 0.0). The 17 candidates and 6-by-4 nested question splits were registered before extraction in `../trajectory-signal-preparation-20261114/PROTOCOL.json`.

Nested selected gain MSE is 0.05635063 versus 0.05627195 for the fold-trained constant: relative improvement **−0.1398%**. Utility difference is **−0.0001502**, with identical accuracy and 1.0254 more complete tokens per question. The registered training gate (at least 5% MSE improvement and positive utility difference) **failed**. Four outer folds selected the constant, one last-token ridge, and one trajectory ridge. The final full-data fit selects trajectory/ridge 100, but that selection does not override the nested result or authorize confirmation claims.

`features.npy` and `manifest.json` retain the raw feature array and exact model/input provenance. `DIAGNOSTIC.json` retains every candidate, outer fold, and held-out prediction summary; `model.json` retains the final fit. The acquisition log, environment, source audit, and exit receipt are preserved. Operational access information is excluded from this scientific archive.

Recreate the figure from the repository root:

```bash
python -m scripts.plot_trajectory_screen
```

Refit using the original audited 512-question acquisition, its training audit, this feature directory, and the frozen protocol with `python -m scripts.fit_trajectory_signal`. The command verifies source hashes, feature integrity, roster order, and last-token replay before reading training answers. Validation data are not needed or used.
