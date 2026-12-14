# Fresh signal-scale development

This is a prospectively frozen development screen, not independent confirmation.

512 previously unassigned training questions have four repeats per action; 128 disjoint validation questions have two. Actions use one exact 128-token prefix and total reasoning caps 128/256/384, with a 4096-token final-answer cap. Costs include every generated prefix, continuation, and final-answer token. Naturally finished prefixes alias STOP and are not extra observations.

Candidates include constant, numeric ridge, full frozen hidden-state ridge, and full hidden-state plus numeric ridge. Six outer and four inner question folds assess the selection process. The final candidate is selected by training-only cross-validation; validation has no hyperparameter search. Validation answers are absent from the shipped cohort, and all validation choices must be sealed before branch generation and replayed before opening answer columns locally.

The fixed price is 0.15 per 1024 tokens. Expansion requires at least 5% gain-MSE reduction in both nested training CV and validation, positive training utility change, and positive validation utility against the constant control and Fixed384. It additionally requires at least 5% validation token savings and no more than a 1 percentage-point observed accuracy drop against both controls. These point-estimate screening conditions are not an inferential noninferiority test. Question-clustered intervals and all failed checks will be reported.

The inference configuration matches the prior solver and sampler. Acquisition batches contain 32 questions, rather than eight, to reduce counterfactual acquisition overhead; measured acquisition throughput must not be interpreted as deployment speedup.

## Current state

Prepared; no new GPU result exists at registration. The immutable source commit and acquisition archive will be attached after execution.
