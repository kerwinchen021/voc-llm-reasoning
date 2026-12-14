# Fixed MATH question reserve

Prepared before any model evaluation on this reserve. Status: **reserved, not run**.

- 512 training questions, 128 validation questions, and 1,152 evaluation questions.
- Training and validation draw from the pinned split mirror training partition; evaluation draws from its test partition. Full original split provenance is not independently certified.
- Excludes MATH-500, cross-partition duplicates, historical question-content matches and explicit MATH IDs in reachable data/config JSON history. Duplicate aliases are blocked together.
- Excludes 21 missing or symbolically unparsed gold surfaces before inference, including 17 in training and four in test. Remaining candidates: 7,481 training and 4,495 test questions. This is a restricted benchmark subset.
- Hash ranking fixes selection independently of model outcomes. Public rosters contain only question IDs and hashes; locally materialized held-out banks have no answers or solutions.
- The exposure audit covers 2,580 reachable JSON/JSONL versions (1,001,461,690 bytes) in examples, artifacts and configs, and conservatively excludes all MATH-500. It does not certify untracked files or backbone pretraining.
- All sources, grader versions and roster hashes are in `MANIFEST.json`; the exposure object inventory is in `EXPOSURE.json`. Three boundary tests cover duplicate aliases, cross-ID content exclusion and held-out label omission.

This reserve does not authorize GPU expansion. Model revisions, the comparison and analysis protocol, newer exposure checks, and the development evidence gate remain prerequisites. No model performance or cross-model generalization is claimed.
