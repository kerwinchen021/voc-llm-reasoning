# Gain/cost controller study — primary complete, supplementary generation running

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
Primary generation completed 50 questions and 336 action rollouts without
runtime/checkpoint errors. Its original archive was downloaded and hashed, but
only manifest/states and non-scoring completion metadata have been extracted.
No action outcome table or score summary has been opened. The 950 saved model
decisions and 50 SelfAssess parses reproduce from the states alone. Two
secondary ablation choices are sealed in PRIMARY_ABLATION_CHOICE_SEAL.json.

A pre-unblinding supplementary sampling amendment reserves the unused 150
questions from the same fixed bank. It permits 150, 100 or 50 questions only if
the explicit wall-time rule fits the *remaining same* cumulative 8-hour budget.
The original 50-question primary endpoint stays unchanged; any pooled results
are supplementary. Models, thresholds, prompts and grading remain frozen.
The metadata-only rule selected 100 supplementary questions; generation is
running with identical policy bytes. The earlier sessions consumed 9651
rounded GPU seconds, leaving a 19029-second cloud guard after the safety
reserve. This is the same cumulative budget, not an additional allowance.
See [the protocol](../../docs/GAIN_STUDY_PROTOCOL.md) for the rule and its limits,
and [the CPU reproduction guide](../../docs/GAIN_STUDY_REPRODUCIBILITY.md) for
audits, role-preserving plots and sealed ablation replay after unblinding.

The interrupted environment-repair attempt is preserved separately and never
used for fitting or formal scoring. Billing/private full instance metadata is
not part of this research archive.
