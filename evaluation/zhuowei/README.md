# Independent evaluation handoff

This directory is Zhuowei's evaluation deliverable for the course project. It
keeps the completed MATH-500 evidence from the earlier four-action controller
separate from the next evaluation of the team's final controller.

## Frozen v68 evaluation

- [50-question comparison of 17 configurations](../../results/v68-remaining-baselines/RESULTS.md) with [method settings](../../results/v68-remaining-baselines/methods.json) and [1,700 scored attempts](../../results/v68-remaining-baselines/report/per_attempt.csv).
- [Online method implementations](paper_baselines/) and [instructions for reproducing the measurements](paper_baselines/REPRODUCE.md).
- [Independent evaluation summary](EVALUATION_SUMMARY.md) and [interactive leaderboard](V68_LEADERBOARD.html). Download the HTML file and open it locally.
- [800 scored v68 token-first attempts](../../results/v68-token-first-800/all_800.csv) across 400 distinct MATH-500 questions and two seeds. The split column identifies 746 formal test attempts, 48 development attempts and 6 supplemental attempts.

[Earlier pilots and raw run logs](../../results/local-trial-logs/README.md) cover the 1- and 10-question runs, rollout records, legacy baseline batches and the interrupted historical-prompt experiment.

## Earlier evaluation handoff

- The [historical archive](archive/README.md) preserves the two earlier,
  nonoverlapping 50-question MATH-500 cohorts and their per-question evidence.
  Those scores belong to the GSM8K-trained four-action controller at commit
  `3bbf8461524b305e2704b491bb47c8bce9502bcd`. They are **not** v60 or
  VoC-S scores.
- [holdout50/selected_ids.txt](holdout50/selected_ids.txt) freezes 50 further
  MATH-500 questions. They exclude all 100 historical questions. The
  [manifest](holdout50/manifest.json) records the dataset revision, selection
  seed, ID hash, and level counts. Answers are not stored here.
- [score_runs.py](score_runs.py) is ready to grade a final model and matched
  baselines from a common JSONL output format. It reports accuracy, generated
  and total tokens, wall time, controller overhead, and paired uncertainty.
- **No final VoC-S score is claimed here.** The current VoC-S analysis uses
  cached development samples. Fresh-question inference still needs a frozen
  online runner and fitted probe parameters from the controller team.

## Run contract

Export one JSONL file containing all methods on exactly the same question and
seed pairs. Each row must have:

```json
{"problem_id":"math500:test/number_theory/515.json","method":"voc_s","seed":103303,"final_answer":"\\boxed{42}","generated_tokens":850,"input_tokens":1200,"wall_seconds":12.5,"controller_seconds":0.2,"tool_calls":0,"tool_seconds":0.0,"actions":["CONTINUE","STOP"],"model_revision":"<frozen model revision>","policy_version":"<frozen policy commit/config>"}
```

`generated_tokens` includes **all** sampled continuations and controller
calls. `input_tokens` includes every submitted prompt and resumed prefix.
`wall_seconds` covers the full solve, including controller and tools;
`controller_seconds` and `tool_seconds` are subsets, not extra charges.
The scorer checks for duplicate records, missing question/seed pairs, changed
reasoner revisions, and invalid cost values.

Install `datasets` and `math-verify[antlr4_13_2]==0.9.0` in the evaluation environment.
The pinned dataset can also be supplied as a JSONL file with its original row
order. Then run:

```sh
python3 evaluation/zhuowei/select_math500.py \
  --dataset-jsonl /path/to/math500-test.jsonl \
  --questions-out /path/to/holdout-questions-without-answers.jsonl
python3 evaluation/zhuowei/score_runs.py \
  --dataset-jsonl /path/to/math500-test.jsonl \
  --selected-ids evaluation/zhuowei/holdout50/selected_ids.txt \
  --runs /path/to/final-and-baselines.jsonl \
  --baseline fixed_budget \
  --out-dir /path/to/evaluation-report
```

The scorer writes `per_attempt.csv` and `summary.json`. For a small
integration check, use a separate 2–3-question ID file and output directory.
The 50-question holdout is reserved for one frozen final evaluation.

## Before the final run

Freeze the controller commit, policy settings, fitted probe transform/weights,
reasoner model revision, seeds, and budget-matched baseline settings. The
controller team's online runner must emit the fields above on new questions.
Use the same grader and question/seed pairs for every method. Follow the
[protocol](PROTOCOL.md); do not use the holdout scores to retune the policy.

