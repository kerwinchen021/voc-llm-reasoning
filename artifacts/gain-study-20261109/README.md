# Gain/cost controller study — frozen, primary evaluation in progress

The complete 100-question training/calibration acquisition contains 1292 paired
rollouts (70 fit / 30 calibration questions), with zero runtime/checkpoint
errors. Official pinned training gold reproduces all 1292 grades. Acquisition
uses 707278 generated tokens including checkpoints.

Eighteen newly fitted artifacts reproduce on the local CPU with a maximum
numerical difference of 1.21e-14; frozen original bytes are retained. The old
20-question transfer artifact is included separately. These 19 artifacts,
four fixed rules and a fully charged single-call SelfAssess define 24 points.

The preregistered runtime rule selected 50 primary held-out questions: observed
solo-prefix speed 44.15 tokens/s, planning speed 26.49 tokens/s. Model/config
hashes are frozen in run/frozen_policy_registry.json and the seal at this level.
No primary test outcomes or scores have been downloaded/inspected at this seal.

A pre-unblinding supplementary sampling amendment reserves the unused 150
questions from the same fixed bank. It may add 150, 100 or 50 questions only if
the explicit wall-time rule fits the *remaining same* cumulative 8-hour budget.
The original 50-question primary endpoint stays unchanged; any pooled results
are supplementary. Models, thresholds, prompts and grading remain frozen.
See docs/GAIN_STUDY_PROTOCOL.md for the rule and its limits.

The interrupted environment-repair attempt is preserved separately and never
used for fitting or formal scoring. Billing/private full instance metadata is
not part of this research archive.
