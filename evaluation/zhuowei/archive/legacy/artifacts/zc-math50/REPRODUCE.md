# Reproduce the MATH-500 comparison on CPU

The archive contains the original fixed-budget responses, frozen policy
decisions, paired action outcomes, and run manifests. The manifests identify
the test questions, seeds, model revision, grader version, and token budgets.
When several source runs contributed to the cohort, `shards/index.json` inside
the archive lists their manifests and original JSONL checksums.

Run from the repository root with Python 3.11. Set `evidence` to the directory
containing this file. Choose an empty `work` directory.

```bash
evidence=artifacts/zc-math50
work=outputs/zc-math50-replay
python -m pip install -e '.[controller,analysis]'
(cd "$evidence" && shasum -a 256 -c inputs.sha256)
mkdir -p "$work"
tar -xzf "$evidence/inputs.tar.gz" -C "$work"
python -m voc_controller summarize-comparison --input "$work/comparison"
python -m scripts.report_math500 --baseline "$work/baseline" \
  --comparison "$work/comparison" --output "$work/report"
diff -u "$evidence/methods.csv" "$work/report/methods.csv"
```

For the 50-question sharded release, regenerate the individual scores and
separate cohort tables with the same ordered IDs and original 10-question baseline.

```bash
python -m scripts.report_math500_cohorts --baseline "$work/baseline" \
  --comparison "$work/comparison" --pilot-baseline "$work/shards/baseline/001" \
  --ordered-ids "$work/shards/selected_ids.txt" --methods "$work/report/methods.csv" \
  --output "$work/cohorts"
```

The first command after extraction recomputes the policy scores from the saved
decisions and repeated outcomes. The reporter checks the matching cohort and
inference settings, then writes the methods table and accuracy–cost plot. The
table includes observed solver, tool and controller times. The plot shows token
cost because the MPS manifests record the backend and precision but omit the
hardware model needed for the reporter's latency panel.

To replay the action-value calibration and sampled-oracle diagnostics, use the
GSM8K-trained policies saved in the repository.

```bash
python -m scripts.diagnose_gain_study --input "$work/comparison" \
  --models artifacts/gain-study-20261109/run/models --output "$work/value_diagnostics.json"
diff -u "$evidence/value_diagnostics.json" "$work/value_diagnostics.json"
```

To repeat the grading audit, install `math-verify[antlr4_13_2]==0.9.0` and save the
[pinned test split](https://huggingface.co/datasets/HuggingFaceH4/MATH-500/resolve/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be/test.jsonl)
as `$work/test.jsonl`. The audit checks its SHA-256, then grades every stored
final answer against the dataset reference.

```bash
python -m scripts.audit_math500_grades --baseline "$work/baseline" \
  --comparison "$work/comparison" --test-jsonl "$work/test.jsonl" --output "$work/grader_audit.json"
diff -u "$evidence/grader_audit.json" "$work/grader_audit.json"
```
