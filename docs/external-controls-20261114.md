# Registered external controls for the repeated-action pilot

Status: implementation and local audit checks only. No external-method GPU
measurements have been collected for this study.

The first runnable comparison uses the official
[DEER implementation](https://github.com/iie-ycx/DEER) at commit
`c9dd19fbffa27f841cfe47502d015b63811b4d1b`.
The exact upstream Qwen3 source and MIT license are in `third_party/deer/`;
`PROVENANCE.json` records their hashes. The source is unchanged. Our wrapper
intercepts engine calls to enforce the registered environment and record cost.

## Comparison and adaptation

Both methods use the pilot's frozen Qwen3-0.6B revision, FP16, eager vLLM,
disabled prefix caching, main sampling temperature 0.6 / top-p 0.95 / top-k 20,
the same initial chat prompt, and a final-answer allowance of 4,096 tokens.
The actual engine metadata must match the pilot before generation starts.

DEER retains its own natural `Wait` cue schedule, official `avg2` confidence
function, strict threshold comparison, near-cap rule, and answer-probe defaults.
Those probes use upstream vLLM defaults, not the main sampling profile; their
actual settings and ordered log-probability entries are recorded. Answer forcing
and repetition-triggered exit are disabled, matching the declared configuration.
We do not reinterpret or silently fix the upstream confidence implementation.

This is a documented small-backbone adaptation. It is not a reproduction of the
authors' large-model benchmark scores. The methods share initial prompts, but
DEER has different trajectories and decision checkpoints. Pairing for statistics
is by question. Identical-prefix causal interventions are confined to the
internal pilot controls.

## Selection before evaluation

The immutable menu in
`examples/cohorts/repeated-pilot-20261114/external-controls.json` contains caps
256 and 384 with thresholds 0.8, 0.9 and 0.95. Each configuration runs twice on
the same 48 validation questions. Select the lowest complete-token cost meeting
the pilot Fixed384 validation accuracy; if none qualifies, select highest
accuracy and explicitly record the unmet target. Freeze budget mixtures at
300–800 tokens before generating external evaluation outputs.

Only the union of configurations needed for the primary choice and frozen
mixtures runs on the 96 evaluation questions, twice each. The GPU input has no
evaluation answers. Exclusive, fsynced seals bind every invocation to its
configuration, question roster, registration hash and validation-lock hash.
Hash checks, timestamp ordering and question coverage precede local grading.

## What is counted and scored

Complete generated cost includes reasoning, every discarded answer probe, and
the final answer. Input/prefill tokens, warmup, failed attempts and truncations
are reported separately. Grading uses only the final-answer generation under
the same `numeric_v2` grader. A correct number in a discarded probe or reasoning
history cannot earn credit. Upstream question-level failures count as incorrect
and retain their spent tokens; an interrupted study cannot become final evidence.

Two repeats are averaged within each question, then questions are resampled in
2,000 paired bootstrap draws. Intervals are pointwise. Validation target budgets
and actual evaluation token costs are both reported. No test-set threshold
search is allowed.

The wrapper logs physical invocation time, but the internal pilot acquired
multiple counterfactual branches. Their wall times are not directly comparable
as deployed-policy latency. Separate online runs are needed for a speedup claim.

## Execution

Use a source bundle that includes the pinned upstream source and `SOURCE_COMMIT`.
The pilot must finish and the CUDA environment must be checked before running:

```bash
python -m scripts.run_external_controls \
  --pilot RUN_DIRECTORY \
  --output NEW_EXTERNAL_DIRECTORY \
  --deadline-epoch APPROVED_ABSOLUTE_DEADLINE
```

After downloading all records, run locally with the pinned official grading
source available:

```bash
python -m scripts.analyze_external_controls \
  --pilot RUN_DIRECTORY \
  --external NEW_EXTERNAL_DIRECTORY \
  --output AUDITED_COMPARISON_DIRECTORY
```

The deadline refuses new calls with less than 120 seconds remaining; it does
not stop the provider instance. Preserve partial files after interruption,
download and inspect them, and Inactivate the existing instance when work ends.
Do not destroy it. Directories are exclusive and are never overwritten by a rerun.

Other external methods remain pending. A method being cited or its source being
audited is not a completed comparison.
