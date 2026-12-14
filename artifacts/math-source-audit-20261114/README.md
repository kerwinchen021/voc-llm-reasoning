# MATH source and grader preparation

This folder contains CPU-only source and grading audits. No model outputs were
generated, and no performance result or sampled confirmation cohort is claimed.

The original [author repository](https://github.com/hendrycks/math) links the
`qwedsacf/competition_math` mirror, which combines 12,500 rows under one split.
The fixed `SevenAIGmbH/MATH-lighteval` mirror supplies 7,500 train and 5,000 test
rows. Their complete four-field row multisets agree, not just their counts.
This verifies the combined inventory; it does not independently certify the
split mirror's original split assignments. Full revisions and file hashes are
recorded in `AUDIT.json`.

Whitespace-normalized problem hashes reveal one duplicate within training and
one question shared between train and test. All 500 questions in fixed
`HuggingFaceH4/MATH-500` are contained in the test mirror, and none occurs in
training. The extracted boxed answers for these 500 match the answer strings in
MATH-500 exactly. After deduplication, excluding the cross-split question and
reserving all MATH-500 questions, the candidate pools contain 7,498 train and
4,499 test questions. These are capacity counts before the final project-wide
exposure and grading eligibility checks, not new independent measurements.

`GRADER_AUDIT.json` pins math-verify 0.9.0, latex2sympy2_extended 1.11.0,
antlr4-python3-runtime 4.13.2, SymPy 1.14.0 and mpmath 1.3.0. Twelve
discriminating checks cover equivalent expressions, ordered tuples, sets,
interval boundaries, truncated boxes, incidental numbers, and last-answer
selection. Four training solutions have no extractable boxed gold answer;
13 other training and four test answers are not symbolically parsed by this
fixed configuration. Their IDs remain visible. They require a declared,
pre-outcome handling rule; they must not be silently dropped after model scoring.
Parse success alone is not an audit of the mathematical correctness of a gold.

To reproduce, download the four fixed files listed in `AUDIT.json` into a local
directory, and save its `files` field as `SOURCE.json` under the key `files`.
Use fresh destination paths so existing receipts are preserved:

```sh
python -m scripts.audit_math_source --source LOCAL_SOURCE \
  --destination LOCAL_AUDIT.json --gold-surfaces LOCAL_GOLD.json
python -m scripts.audit_math_grader --source LOCAL_GOLD.json \
  --destination LOCAL_GRADER_AUDIT.json
```

The first command requires PyArrow; the second requires the pinned grading
packages. Raw solutions and labels are not distributed in this folder. Future
GPU expansion remains conditional on the separately frozen development gate.
