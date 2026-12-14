# Nonlinear training-only signal diagnostic

Only the audited 512-question training acquisition was used. The original validation data and its answers were not used by this program. Candidate definitions were frozen before this fit.

- Final selected family: **constant**.
- Nested-CV relative gain-MSE improvement against constant: **-0.5351%**.
- Nested-CV utility difference: **-0.00293539**.
- Training gate: **failed**. No fresh validation or GPU expansion is supported by this diagnostic.
- Total local diagnostic time: 7.320 seconds; no GPU acquisition.

All candidate/fold scores and source hashes are preserved in `DIAGNOSTIC.json`. `model.json` is inspectable JSON. A failed training screen is retained as a negative result and does not replace the original frozen screen.
