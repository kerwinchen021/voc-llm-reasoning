# P0: preserved four-action baseline

The repository audit is at `research/stochastic_voc/REPOSITORY_AUDIT.md`. Original reasoner, Q target, greedy ordering, action feasibility, verification and terminal continuation are unchanged. The compatible five-head linear controller is reused without fitting; the newer 1.7B action-menu studies are separate.

Eleven policy tests passed, including exact original greedy compatibility on 200 saved states across both existing controller families. Five online/reference tests passed, covering decision commitment before outcome generation, full prefix cost, paired independent seeds, rejected incomplete references, and split-reference evaluation. Test fixtures are not research outcomes.

Historical cached replay is reproduced from raw action records. Primary 50 questions: greedy 67.0% / 596.28 full tokens; validation-selected reference_c2 65.6% / 574.40. Supplementary 100: greedy 64.5% / 623.94; reference_c2 65.6% / 573.174. The primary accuracy effect is -1.4 pp, not a win; supplementary +1.1 pp has a 95% interval spanning zero. Frozen reference settings are not changed in response.

Fresh online P1 and independent-reference P2 collection are the next evidence; data preparation and GPU startup are not a reproduced performance result.

## Completion note (2026-11-18)

The frozen baseline has now been compared with ten alternatives using fresh inference; independent conditional-prefix reference sampling is also complete. All 757 action trajectories passed local regrading and cost/source audit. See P1_STOCHASTIC_POLICIES.md, P2_RELIABILITY.md and FINAL_RESEARCH_REPORT.md. Historical cache figures above remain cache results, and are not pooled with the fresh pilot.
