# Reproduce the hard-question follow-up on CPU

From the repository root, set `release` to the published directory containing this file and `official` to a local copy of the pinned MATH-500 `test.jsonl`. Its SHA-256 is recorded in `audit.json`. The original 50-question inputs and score table are available under `artifacts/zc-math50`. Use Python 3.11 with the project controller dependencies and Math-Verify 0.9.0 installed. Choose an unused replay directory.

```bash
work=outputs/hard50-replay
mkdir -p "$work/raw"
tar -xzf "$release/raw_inputs.tar.gz" -C "$work/raw"
python -m scripts.report_math500_hard_followup \
  --original artifacts/zc-math50 --ids "$release/selected_ids.txt" --test-jsonl "$official" \
  --baseline-shards "$work"/raw/baseline-* --comparison-shards "$work"/raw/comparison-* \
  --output "$work/report"
diff -u "$release/methods.csv" "$work/report/methods.csv"
diff -u "$release/comparison.json" "$work/report/comparison.json"
```

The replay checks sample membership and model settings, regrades all generated answers, recomputes policy costs and intervals, and verifies the raw archive. It runs from saved outcomes with no model inference.
