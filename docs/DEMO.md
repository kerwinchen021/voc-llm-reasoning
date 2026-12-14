# Run the v68 early-exit controller

When does the controller stop generating an answer, and what does that cost in accuracy and tokens? This walkthrough runs Qwen3-0.6B on three MATH-500 questions outside the frozen holdout. Each method sees the same questions and two seeds. Use the 18 attempts to check the pipeline. The sample is too small to estimate benchmark performance.

## 1. Set up a clean environment

Use Python 3.11 and a Bash or Zsh shell. If you already have a checkout, start at its root and skip the first two commands. Keep the same shell open throughout.

```bash
git clone https://github.com/kerwinchen021/voc-llm-reasoning.git
cd voc-llm-reasoning
python3.11 -m venv .venv/v68
source .venv/v68/bin/activate
python -m pip install -r inference/requirements.txt
```

The [v68 environment](../inference/requirements.txt) pins Transformers 5.24.0. Keep the older `voc-baseline[hf]` dependencies in a separate environment. The [controller weights](../controller/v68/model/) are included. The first real run needs access to Hugging Face for the [pinned Qwen model](../controller/v68/model/voc_v68_controller.json) (about 1.2 GB) and [MATH-500 test split](../evaluation/zhuowei/select_math500.py). Inference runs locally without a paid API.

## 2. Check the code without downloading a model

```bash
unset VOC_E2E
python -m unittest discover -s tests
(cd evaluation/zhuowei && python -m unittest discover -s tests)
python -m pytest controller/v68/tests -q
```

Look for `OK` in the first two suites and `29 passed` in the controller suite, which needs `pytest` from [the controller's CPU requirements](../controller/v68/requirements-cpu.txt). The [pipeline test](../tests/test_e2e.py) uses a simulated controller and numeric grading. A skip for the real-model test is expected. For a shorter **real** check, the following command runs one question on CPU with one seed, three methods and Math-Verify. It uses a 64-token fixed cap and temporary files. Skip it if you are running the full walkthrough below.

```bash
VOC_E2E=1 python -m unittest discover -s tests -p 'test_e2e.py' -v
```

## 3. Run and score three questions

The [input list](../inference/smoke3_ids.txt) starts with `math500:test/precalculus/807.json`. The first command block prints the corresponding question without its reference answer. Each run gets its own output directory.

```bash
mkdir -p outputs
run=$(mktemp -d outputs/v68-demo.XXXXXX)
echo "$run"
python inference/make_questions.py --ids inference/smoke3_ids.txt \
  --out "$run/questions.jsonl"
head -n 1 "$run/questions.jsonl"
```

Allow several minutes for 18 generations on CPU. The default `--dtype auto` selects FP16 on CPU, MPS and CUDA. Use `--device cuda` on an NVIDIA GPU or add `--dtype float32` for a CPU that needs FP32. Keep the device and precision fixed across methods.

```bash
python inference/run_math500.py --questions "$run/questions.jsonl" \
  --device cpu --seeds 103303 103307 \
  --methods voc_balanced no_early_exit fixed_cap_256 \
  --out "$run/runs.jsonl"
python evaluation/zhuowei/score_runs.py --selected-ids inference/smoke3_ids.txt \
  --runs "$run/runs.jsonl" --baseline no_early_exit --out-dir "$run/report"
```

## 4. Inspect the evidence

The [runner](../inference/run_math500.py) should report `18 runs to do` in a fresh directory. The [scorer](../evaluation/zhuowei/score_runs.py) writes one graded row per attempt in `report/per_attempt.csv` and two paired comparisons in `report/summary.json`. Check the counts and compare the three decisions for the first question and seed.

```bash
python - "$run" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
rows = [json.loads(line) for line in (root / "runs.jsonl").read_text().splitlines()]
report = json.loads((root / "report/summary.json").read_text())
assert len(rows) == 18
assert set(report["methods"]) == {"voc_balanced", "no_early_exit", "fixed_cap_256"}
assert all(m["questions"] == 3 and m["attempts"] == 6 for m in report["methods"].values())
assert len(report["comparisons"]) == 2
pairs = {}
for row in rows:
    key = (row["problem_id"], row["seed"])
    assert row["think_sha"] and pairs.setdefault(key, row["think_sha"]) == row["think_sha"]
assert len(pairs) == 6
print("method | action | answer tokens | generated tokens | final answer")
for r in rows[:3]:
    print(r["method"], r["action"], r["answer_tokens"], r["generated_tokens"], r["final_answer"], sep=" | ")
print("candidate | accuracy change (pp) | generated tokens saved (%)")
for c in report["comparisons"]:
    p = c["point"]
    print(c["candidate"], p["accuracy_delta_pp"], p["generated_token_savings_pct"], sep=" | ")
PY
```

### Example from the CPU walkthrough

For the first query, the model converted the Cartesian point (0, 3) to polar coordinates. On CPU with FP16 and seed 103303, the first three rows printed the following values.

```text
method | action | answer tokens | generated tokens | final answer
voc_balanced | natural_end | 255 | 319 | \boxed{(3, \frac{\pi}{2})}
no_early_exit | natural_end | 255 | 319 | \boxed{(3, \frac{\pi}{2})}
fixed_cap_256 | natural_end | 255 | 319 | \boxed{(3, \frac{\pi}{2})}
```

All three methods finished within the shortest cap, so this example illustrates a natural finish. See [a successful early stop and a failure](../results/README.md#when-did-stopping-help-or-hurt) for cases in which the policies actually differed.

Read `stop` as a learned exit, `natural_end` as the model finishing, and `cap` as reaching the answer budget. The balanced policy and `no_early_exit` allow 512 answer tokens. The fixed baseline allows 256. Generated tokens also include thinking and final-answer extraction. A positive saving means fewer generated tokens than `no_early_exit`. Check `correct` and `grade_status` in the CSV to see which answers changed. Exact answers, timings and savings can vary by device.

## Troubleshooting

- **Zero runs to do or an interrupted run.** The runner skips completed method, question and seed combinations. Repeat the same commands with the same `$run` to resume. Start section 3 again for a fresh run or after changing the model, device or weights.
- **Different thinking samples.** If the runner warns about a mismatch or the `think_sha` check fails, inspect the rows for that question and seed. Matched comparisons require the same thinking prefix for all three methods. Repeat the run in a fresh directory on a deterministic device before interpreting the differences.
- **Download failure.** With the pinned model cached, you can supply `--dataset-jsonl /path/to/math500.jsonl` to both the question builder and scorer. The file must contain all 500 rows in the pinned order, including the reference answers.
- **Apple MPS error or insufficient GPU memory.** Use the CPU command above in a fresh run directory.
