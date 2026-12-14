# Experiment settings

- `fixture.json`: offline scripted toy run, never a benchmark experiment.
- `gsm8k_smoke.json`: 20 selected GSM8K training problems, one seed, three
  reasoning caps, and a shared 128-token answer allowance.
- `math500_eval.json`: all 500 held-out problems. Use only after validation
  choices and the backbone are frozen; requires the optional math dependency.

Paths in JSONL configurations are relative to the configuration file.
`--limit` overrides the sample count and is saved in the effective manifest.
GSM8K training problems are hash-partitioned approximately 80/20 into train
and validation using normalized question text, independent of random seed.
Selection is shuffled once and shared across all budgets and inference seeds.
Test splits require `purpose=evaluation` and `partition=all`.

Hub branches such as `main` are resolved to immutable snapshot revisions at
load time and recorded. For final repeated experiments, replace `main` with
the recorded commit SHA in the config. Archive the recorded package versions
in a lock/environment file after real-model validation. No dependency lock
has been validated on target GPU hardware yet.

Record model/checkpoint and dataset revisions, problem-level splits and
sample IDs, seed(s), prompt, decoding settings, checkpoint schedule, action
eligibility, continuation allowance, total budget, final-answer allowance,
rollout repetitions, tool limits, and the cost convention including lambda.

Also record controller architecture, regression/ranking loss weights,
calibration protocol, confidence thresholds, and oracle settings once chosen.

Proposed smoke test (not a proposal requirement): 20 GSM8K training problems,
512 / 1024 / 2048 reasoning-token budgets, and up to 128 final-answer tokens.
The base model and GPU configuration are not fixed by this scaffold.
These numbers and the example 0.6B backbone are development suggestions.
