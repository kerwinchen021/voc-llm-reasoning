# Zhuowei's evaluation work

Branch: `codex/zc-evaluation`, based on Panfeng's commit `2a6f38d`.
This branch starts the MATH-500 evaluation work and can progress independently
of further Controller changes.

## First contribution

- Add synthetic checks for symbolic equivalence, incorrect answers, missing
  answers, and the MATH-500 dataset interface.
- Add `configs/math500_full_answer_eval.json` with the existing frozen model
  revision and a 4096-token final-answer allowance.
- Start with fixed-budget caps of 256 and 768 tokens, corresponding to the
  current 256-token checkpoint and one 512-token continuation.

Run the CPU-only checks from the repository root:

```bash
python -m pip install -e '.[math]'
python -m unittest discover -s tests -p test_math_evaluation.py -v
```

The data-interface check uses handwritten rows. No benchmark examples, model
weights, or GPU inference are needed for these checks.

Validated locally with Python 3.11 and Math-Verify 0.9.0: all five checks pass.
Without the math extra, symbolic checks are skipped so the existing lightweight
test suite can still run; install the extra to exercise all five checks.

## Next steps

1. Freeze the MATH-500 model, dataset revision, grading, and inference settings.
2. Run the fixed-budget baseline and collect accuracy, tokens, latency, and errors.
3. Connect the Controller and other baselines to the same evaluation protocol;
   report results and then take ownership of one missing ablation.

Use MATH-500 only for held-out evaluation. Select settings on training/validation
data. The baseline profile is a starting configuration, not a completed
Controller comparison or a performance claim.

Further Panfeng updates can be merged into this branch as needed. Coordinate
shared grading or inference changes before editing those files.
