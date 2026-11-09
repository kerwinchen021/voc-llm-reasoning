# Crossfit refinement — training-only prototype

The original150 test outcomes informed this follow-up design. They are not loaded for fitting or selection. The100-question pool is original training/calibration data; nested CV results below are development evidence, not independent test accuracy.

Five outer folds, four inner folds, shared heads across six prices and a fixed Continue fallback follow the pushed protocol. The primaryλ=.1 engineering spending gate fails: token saving2.344% is below10%. No reserved test questions have been run for this prototype.

| λ | Outer-CV accuracy | Full tokens/query | Saving vsContinue |
| --- | ---: | ---: | ---: |
| 0 | 77.00% | 888.02 | +0.03% |
| 0.05 | 77.25% | 876.14 | +1.37% |
| 0.1 | 77.25% | 867.50 | +2.34% |
| 0.2 | 77.00% | 854.55 | +3.80% |
| 0.4 | 75.25% | 677.79 | +23.70% |
| 0.8 | 71.00% | 478.45 | +46.14% |

`prototype100/training_source.py` preserves the exact CPU-prototype source matching the registry hash. The production trainer uses the existing core mixture helper to avoid installing plotting dependencies on the GPU; replay confirms the same prototype spending gate.

New100 training questions are frozen in examples/cohorts/refinement-20261109. A bounded GPU stage may collect these and refit the200-question pool. Only a passed gate and sufficient remaining time permit an independent30/50-question follow-up pilot. The original50-question primary and150-question supplementary study remain unchanged.

Budget is the same project-total USD20:18391 rounded seconds already used; at most10289 cloud seconds remain after safety reserve. The larger USD14 future estimate was not new authorization.

[Protocol](../../docs/CROSSFIT_REFINEMENT_PROTOCOL.md) · [Progress](../../docs/PANFENG_PROGRESS.md)
