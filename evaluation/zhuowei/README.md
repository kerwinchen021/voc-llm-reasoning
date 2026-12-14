# MATH-500 evaluation package

[Evaluation summary](EVALUATION_SUMMARY.md) · [Leaderboard](V68_LEADERBOARD.md) · [17 configurations](../../results/v68-remaining-baselines/RESULTS.md) · [Replay instructions](paper_baselines/REPRODUCE.md)

## Data and scoring

- [select_math500.py](select_math500.py) verifies the ordered MATH-500 revision, excludes 100 earlier questions and deterministically selects the [50 original holdout IDs](holdout50/selected_ids.txt). The [manifest](holdout50/manifest.json) records dataset and selection hashes.
- [score_runs.py](score_runs.py) matches each method to the same problem and seed pairs. It validates coverage and costs, calls the [grader](grading.py), and produces `per_attempt.csv` and `summary.json`. The [replication analysis](../../results/v68-random-stop-replication/analyze.py) computes the study-specific paired contrasts.
- [paper_baselines/](paper_baselines/) contains baseline implementations and scripts for the broader comparisons. The [frozen archive](replay-inputs.tar.xz) holds measured responses and development inputs. The [replay instructions](paper_baselines/REPRODUCE.md) include a checksum and re-scoring commands.

## Runner output

Write one JSON object per method, question and seed. Inspect an [actual two-question replay](../../results/v68-stop-examples/runs.jsonl) for complete examples.

| Fields | Meaning |
|---|---|
| `problem_id`, `method`, `seed` | Unique attempt key. Every compared method needs the same set of question and seed pairs. |
| `final_answer` | Final answer for grading. Preserve missing or malformed answers so that the denominator stays fixed. |
| `generated_tokens`, `input_tokens` | Generated tokens across thinking, answer and final readout. Inputs include prefixes submitted to fresh forward passes. |
| `wall_seconds`, `controller_seconds`, `tool_seconds`, `tool_calls` | Total solve time already includes controller and tool time. |
| `actions`, `model_revision`, `policy_version` | Decision trace and provenance. |

## Reading the historical material

- [Four-action controller, tests and replay inputs](archive/legacy/README.md) cover the initial 50 and the additional 50 hard questions.
- [Pilot runs and raw logs](../../results/local-trial-logs/README.md) include partial runs and diagnostics. The [file index](../../results/local-trial-logs/files.tsv) lists sizes and checksums.

The [initial protocol](PROTOCOL.md) is a pre-run record. Its integration notes describe the pending work at that time. The [completed evaluation](../../results/README.md) documents the executed comparisons. Earlier [archived cohorts](archive/README.md) used a different controller. The [800-row export](../../results/v68-token-first-800/README.md) identifies each row's split explicitly.
