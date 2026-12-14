# Original Q optimizer convergence diagnosis

This CPU-only check asks whether incomplete numerical optimization explains the archived controller's disappointing decisions. It does not change the frozen reasoner, original checkpoints, feature set, utility targets, or the running v6 collection. All twenty diagnostic heads were fitted using training rows only and sealed before validation scoring. The validation sets were inspected in earlier work, so these are exploratory development results.

The alternative solver minimizes the mean original squared-error and confidence-weighted pairwise ranking objective with the original action-frequency-weighted non-bias decay. The scalar update clipping in the original SGD is an optimizer operation, not a loss term. No scalar clipping is active at either endpoint. Five directional finite differences per head verify derivatives; a separate literal scalar-update reconstruction checks all forty original/refined endpoints against the vectorized objective. Maximum gradient discrepancy is below 1e-10. The solver converged on all twenty heads. This changes the fitting algorithm and is only a diagnostic, not an exact reproduction of original SGD.

| Archived fit | Reused validation questions | Accuracy (%) before → after | Full tokens before → after | Advantage RMSE before → after | Changed choices |
| --- | ---: | --- | --- | --- | ---: |
| original70 | 30 | 72.5000 → 72.5000 | 601.8667 → 617.4417 | 0.34079 → 0.39326 | 1 |
| original70 | 64 | 75.3906 → 75.0000 | 612.2422 → 613.3750 | 0.28134 → 0.32443 | 4 |
| n44001-d1 | 64 | 73.8281 → 73.8281 | 650.3828 → 659.5703 | 0.24936 → 0.24928 | 1 |
| n44003-d1 | 64 | 74.2188 → 73.8281 | 675.2266 → 674.9023 | 0.25061 → 0.25052 | 2 |
| n44009-d1 | 64 | 73.8281 → 73.8281 | 676.5391 → 676.5391 | 0.25291 → 0.25289 | 0 |

Refining the original70 heads lowers mean training objective from 0.187024 to 0.185963, but worsens development advantage prediction and does not improve the accuracy–token frontier. For the three expanded256 fits, the mean objective decreases by only about 0.000026–0.000034; decisions stay mostly unchanged and no fit gains accuracy. These findings do not support incomplete optimization as a useful remedy for the current performance gap. They do not prove the linear representation is the unique cause: finite counterfactual noise, regularization, state coverage and the objective can also matter. No accuracy equivalence follows from unchanged observed grades or degenerate paired intervals.

## Bootstrap dependence found during the audit

The original fitter constructs head seeds as fit_seed+member. Consequently, the full-data ensembles with fit seeds42/43/44 use seed ranges42–46,43–47,44–48. Fifteen nominal members contain only seven distinct bootstrap streams; shared-seed member weights match exactly. These are dependent fits, not independent repetitions, and never distinct pretrained models.

The immutable primary v6 protocol is preserved. A supplementary max-training-scale check was registered before inspecting v6 policy outcomes, using fit seeds1042/2042/3042 at all five budgets (fifteen nonoverlapping head streams). It will run after primary acquisition and audit. Both analyses share the same development problems and noisy two-draw outcomes; the supplementary seeds do not create independent confirmation. No reserved80 data are used.

Artifacts: `artifacts/stochastic-optimization-diagnosis-v1/{summary,HEADS_SEALED,AUDIT}.json`. Protocol: `research/stochastic_voc/optimization-diagnosis-v1/PROTOCOL.json`. Compute: 9.40 local CPU wall seconds for fitting and scoring; zero GPU work. The original source and all previous checkpoints remain byte-identical.
