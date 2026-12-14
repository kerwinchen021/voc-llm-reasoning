# Repeated paired-action pilot

Status: protocol and code prepared; the existing instance is again queued in provider Scheduling. The earlier attempt ended in Inactive with its disk preserved. No new GPU result is claimed. See the [execution status](../artifacts/repeated-pilot-20261114/STATUS.json).

## Fixed design

- Frozen Qwen3-0.6B revision `c1899de289a04d12100db370d81485cdf75e47ca`, FP16, eager execution, CUDA Graph off, prefix caching off, batches of eight.
- 96 previously unused training questions, four samples per action; 48 independent validation questions and 96 independent evaluation questions, two samples per action. Question IDs and normalized text are disjoint from historical cohorts and each other.
- A single 128-token prefix per question. STOP, continue to 256, or continue to 384 cumulative reasoning tokens. Each action starts from the exact same saved prefix, with separate deterministic random streams per question, action, stage, and repeat. Naturally ended prefixes only finalize.
- Every final answer has an allowance of 4096 tokens. Full output cost counts initial reasoning, action continuation, and the entire final answer. Final-answer truncation is reported, not silently excluded.
- Maximum 2,016 action outcomes. This small study diagnoses repeated labels and recoverability; it does not establish a cross-model scaling law.

## Learning and selection

Each question has equal training weight after averaging its four outcomes. Joint correctness categories estimate rescue and spoil under the declared independent-stream coupling; their difference is expected correctness gain. They are not deterministic causal labels for an individual question.

Candidates use causal numeric features, or the same features plus a frozen last-token Qwen representation reduced to 16 PCA components. PCA, feature scaling, and ridge fits are learned inside each of six question-level folds. Training-only cross-validation chooses feature family and regularization using net-gain prediction error. Cost predictions use full generated tokens. A same-feature single-repeat model is an explicitly descriptive ablation.

Fixed caps, same-feature confidence and gain-only rules, and mean-cost rules are included. Validation selects minimum expected full tokens at the Fixed384 validation accuracy; if no candidate reaches that target, it selects highest validation accuracy. Validation also freezes question-independent mixtures at registered token targets. Evaluation has no gold answers on the GPU runner. Decisions are written and flushed before any evaluation action outcomes are generated.

All policy grids are descriptive unless identified as validation-frozen choices. Bootstrap sampling resamples questions with their repeats kept together. Actual engine and package versions, model and cohort hashes, exact token traces, feature-forward timing, planner timing, and acquisition timing are retained. Counterfactual acquisition timing includes unchosen branches and must not be described as deployed-policy speedup.

## Reproduction

Prepare once with `python -m scripts.repeated_pilot_design`. Validate the bank with `validate_bank()` in that module. Run focused checks with `python -m unittest tests.test_repeated_pilot tests.test_repeated_pilot_audit tests.test_paired_training_noise -v`.

On the existing GPU environment, after checking dependencies and caching the pinned model, write the source commit to `SOURCE_COMMIT` and run:

```bash
python -m scripts.run_repeated_pilot --output outputs/repeated-pilot/run --deadline-epoch APPROVED_DEADLINE_EPOCH
```

The deadline refuses a new generation stage with less than 120 seconds remaining. It does not forcibly terminate an in-flight engine call or stop provider billing. The operator must monitor the run, retrieve and verify the output, then inactivate the existing instance and preserve its disk. Do not destroy or replace it.

After retrieving a complete real run, grade locally against the pinned official source:

```bash
python -m scripts.analyze_repeated_pilot --source outputs/repeated-pilot/run --destination artifacts/repeated-pilot/analysis
```

The audit rejects fixture and incomplete runs, altered outcome or feature files, missing or duplicated seal batches, changed policy menus, retrospective decisions, and inconsistent token counts. Evaluation feature hashes and every policy choice are sealed before action generation. Confidence intervals resample complete questions, retaining both evaluation repeats. These checks establish reproducible record consistency; the small pilot still requires independent confirmation.

Published external methods are handled in a separate [registered comparison](external-controls-20261114.md), with probe/oracle overhead counted. The first implementation instruments pinned official DEER code and is not yet GPU-validated. Internal confidence controls in this pilot are not claimed as replicas of a published method.
