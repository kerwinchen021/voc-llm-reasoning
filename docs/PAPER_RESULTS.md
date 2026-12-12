# From paper tables to experiments

[Project overview](../README.md) · [Run a small example](DEMO.md) · [Controller training](../controller/v68/README.md) · [MATH-500 replication](#independent-replication)

*The Price of Thought: Learning When LLMs Should Stop Reasoning* asks when another token is worth its cost. The paper evaluates stopping rules on saved trajectories and separately checks live generation. The repository also contains an independent MATH-500 study with its own question sets and timing measurements.

## Where to check a claim

| Paper location | Question | Available evidence |
|---|---|---|
| §4, Appendix A | How does the policy learn when to stop? | [Collect exits](../controller/v68/scripts/collect_exits.py), [fit and cross-validate](../controller/v68/scripts/train_eval.py), [export](../controller/v68/scripts/export_policy.py), [run online](../controller/v68/scripts/voc_controller.py) |
| Tables 1 and 6 | What is a doubling of the token budget worth? | [Scoring rule](#development-results) and paper estimates. The complete set of reference configurations for refitting the curves is outside this release. |
| Tables 2, 3 and 7–9 | What changes when we shorten the answer? | [Recorded development means](../controller/v68/results/dev_qwen3_0.6b.json) for the reference, full answer, fixed caps and three VoC modes. The paper gives the full sweep, per-task comparisons, native caps and bootstrap intervals. |
| Tables 4 and 12 | Does the development policy transfer to MATH-500 and GSM8K? | [Full benchmark results](#full-benchmarks) from the paper. The separate [replication CSV](../results/v68-random-stop-replication/test/report/per_attempt.csv) covers 123 MATH-500 questions. |
| Tables 5, 10 and 11, Figure 5a | How do model size, native thinking and controller capacity affect results? | The paper reports these experiments. The released [weights](../controller/v68/model/) target Qwen3-0.6B. |
| §7, Figure 5b, Table 13 | What do VERIFY and RESTART add? | [Five four-action results](#four-action-experiments), archived implementations and [external comparisons](#external-methods-in-table-13) |
| Appendix I | Does replay predict online savings? | The paper reports a live check on 1,100 development questions. The [CPU walkthrough](DEMO.md) tests the online pipeline on three MATH-500 questions. |

## Development results

The development set combines [477 numeric MMLU-Pro questions](../controller/v68/data/cohort477.jsonl) and [623 TabMWP questions](../controller/v68/data/cohort623.jsonl). Four seeds per question yield 4,400 attempts per setting. We split by question and evaluate each half with a controller trained on the other half. The [deployment export](../controller/v68/model/voc_v68_controller.json) fits all development questions after evaluation.

**Decision rule.** The model samples up to 64 thinking tokens, then writes up to 512 answer tokens greedily. At each answer position, two 64-dimensional projections and six scalar features give a 134-dimensional state. A 135-parameter logistic head estimates the chance of a correct exit. A 136-parameter policy combines the state, a smoothed estimate and a bias. Each operating mode therefore uses **271 parameters** for the decision. Training maximizes expected correctness minus `λ × generated tokens / 1024` using the saved exit outcomes. [Feature definitions and generation settings](../controller/v68/README.md)

**Two comparisons matter.** With balanced VoC, the mean falls to 285.93 generated tokens at 42.89% accuracy. Against Original70 (725.41 tokens, 39.25%), this saves 60.58% and gains 3.64 percentage points. Against a full answer with the same short thinking stage (333.78 tokens, 43.32%), early exit alone saves 14.34% and costs 0.43 points. The calculations use unrounded values.

Run this command from the repository root to rebuild the [development table](../controller/v68/results/dev_qwen3_0.6b_table.md) from the stored means. To collect new exits and retrain, follow the [training guide](../controller/v68/README.md#3-train-from-saved-trajectories-or-new-data).

```bash
python3.11 controller/v68/scripts/make_table.py controller/v68/results/dev_qwen3_0.6b.json
```

**Exchange rate.** On the development tasks, let Δ be the accuracy gain in percentage points over a reference using T₀ tokens. For a method using T tokens, the rate score is `Δ − b × log₂(T / T₀)`. The pooled fit in Table 1 gives b = 4.58 points per doubling. Changing the comparison methods changes this slope. Table 4 uses a separate benchmark-specific comparison.

## Four-action experiments

Each row below uses the same 4,400 development attempts. Follow a result link to its `summary` entry in the archived JSON. Costs include tokens spent on checks and additional attempts.

| Table 13 controller | Accuracy | Mean tokens | Saved result |
|---|---:|---:|---|
| Greedy, accuracy-first | 44.36% | 389 | [v68B, greedy @v60](https://github.com/kerwinchen021/voc-llm-reasoning/blob/c80920308ffbae6075c45530bca4c86f3504eb36/runs/2026-11-21-mmlupro-485-m5-pro/v68-answer/analysis/V68B_4ACT_SUMMARY.json#L4107-L4124) |
| Lower-cost RESTART | 43.64% | 364 | [v68C, greedy @v60](https://github.com/kerwinchen021/voc-llm-reasoning/blob/c80920308ffbae6075c45530bca4c86f3504eb36/runs/2026-11-21-mmlupro-485-m5-pro/v68-answer/analysis/V68C_SUMMARY.json#L4107-L4124) |
| Arithmetic VERIFY | 42.91% | 344 | [v69, greedy @v60](https://github.com/kerwinchen021/voc-llm-reasoning/blob/c80920308ffbae6075c45530bca4c86f3504eb36/runs/2026-11-21-mmlupro-485-m5-pro/v69-verify/analysis/V69_4ACT_SUMMARY.json#L4107-L4124) |
| Greedy, token-saving | 41.05% | 274 | [v68B, greedy @Original70](https://github.com/kerwinchen021/voc-llm-reasoning/blob/c80920308ffbae6075c45530bca4c86f3504eb36/runs/2026-11-21-mmlupro-485-m5-pro/v68-answer/analysis/V68B_4ACT_SUMMARY.json#L3981-L3998) |
| Learned gate | 41.23% | 281 | [v68B, gate @Original70](https://github.com/kerwinchen021/voc-llm-reasoning/blob/c80920308ffbae6075c45530bca4c86f3504eb36/runs/2026-11-21-mmlupro-485-m5-pro/v68-answer/analysis/V68B_4ACT_SUMMARY.json#L4017-L4034) |

The two-action accuracy-first policy scored **43.11% at 318 tokens**. The four-action accuracy-first variant gained **1.25 points** at about **1.8 points per 100 additional tokens**. This is close to the paper's estimated local rate of 2.1 points per 100 tokens. We kept the simpler two-action policy for deployment.

The archived implementations show how [a full restart](https://github.com/kerwinchen021/voc-llm-reasoning/blob/c80920308ffbae6075c45530bca4c86f3504eb36/runs/2026-11-21-mmlupro-485-m5-pro/v68-answer/analysis/v68_4act.py#L154-L156), [a lower-cost restart](https://github.com/kerwinchen021/voc-llm-reasoning/blob/c80920308ffbae6075c45530bca4c86f3504eb36/runs/2026-11-21-mmlupro-485-m5-pro/v68-answer/analysis/v68_4act_b.py#L133-L143) and [arithmetic feedback](https://github.com/kerwinchen021/voc-llm-reasoning/blob/c80920308ffbae6075c45530bca4c86f3504eb36/runs/2026-11-21-mmlupro-485-m5-pro/v69-verify/analysis/v69_4act.py#L63-L71) use recorded outcomes. The [arithmetic checker](https://github.com/kerwinchen021/voc-llm-reasoning/blob/c80920308ffbae6075c45530bca4c86f3504eb36/runs/2026-11-21-mmlupro-485-m5-pro/v69-verify/src/arith_verify.py) evaluates exact rational expressions. Training those variants requires the original exit and verification data. The [current runner](../inference/run_math500.py) offers STOP and CONTINUE for VoC.

### External methods in Table 13

The [external baseline scores](https://github.com/kerwinchen021/voc-llm-reasoning/blob/c80920308ffbae6075c45530bca4c86f3504eb36/runs/2026-11-21-mmlupro-485-m5-pro/ext-baselines-a/analysis/EXT_A_SCORES.json#L2189) use a separate reference run. For each method read `final[configuration].all` for all 4,400 attempts. The reference fields `acc_o70` and `cost_o70` average 40.30% and 737.41 tokens in this file. For example, DEER at its paper default scored 45.14%, a gain of 4.84 points over that reference. The five controller rows above use 39.25% and 725.41 tokens.

<details>
<summary>Print all 13 rows from the archived summaries with Git and Python 3.11</summary>

Run from a full clone containing the `local-handoff-2026-11-23` branch. For a shallow or single-branch clone, first run `git fetch origin local-handoff-2026-11-23`. Git reads the four JSON blobs linked above by their immutable object IDs. This check uses saved summary statistics and requires no model.

```bash
python3.11 - <<'PY'
import json
import subprocess

def read(blob):
    return json.loads(subprocess.check_output(["git", "cat-file", "blob", blob]))

b = read("34bef60be0f753dd67cdb3524e724f23b6d7170d")["summary"]
c = read("521c5864e2da6c243d62b43fb89d44f560837886")["summary"]
v = read("d9fa1381794ecce4a57da154681ccc75117e1844")["summary"]
external = read("a81b7df3cdf071481eac54fcd18b9fee305b927e")["final"]

def show(name, result, cost):
    assert result["n"] == 4400
    print(f"{name:30} {result['acc']:6.2f}% {result[cost]:5.0f} tokens {result['delta']:+6.2f} pp")

for name, data, rule in [
    ("Accuracy-first", b, "greedy@v60"),
    ("Lower-cost restart", c, "greedy@v60"),
    ("Arithmetic verification", v, "greedy@v60"),
    ("Token-saving", b, "greedy@Original70"),
    ("Learned gate", b, "gate@Original70"),
]:
    show(name, data["SEL:4act-" + rule], "tok")

for key in [
    "deer[paper_default]", "codestop[paper_default]", "dynasor[paper_default]",
    "es_conv[paper_default]", "halt_entropy[tuned_no_saving]", "s1_budget[tuned]",
    "nothinking[only]", "native_full[only]",
]:
    show(key, external[key]["all"], "cost")
PY
```

</details>

## Full benchmarks

In Table 4 the score is the method's accuracy minus the best accuracy from simple budgeting at the same token cost. The reference combines fixed answer caps and capped native thinking. The table below shows the development-trained Qwen3-0.6B policy.

| Benchmark | Questions × seeds | Accuracy | Score at matched cost |
|---|---:|---:|---:|
| MATH-500 | 500 × 2 | 41.5% | +5.09 |
| GSM8K | 1,319 × 1 | 64.1% | +0.56 |

The two scores sum to **+5.65**, the highest combined score in Table 4. Raw accuracy depends on the budget. For example, Table 12 reports 44.1% for the full answer on MATH-500 at 474 tokens versus 41.5% for token-first VoC at 387. The full benchmark predictions and comparison curves are outside this release.

## Independent replication

The [replication](../results/v68-random-stop-replication/test/RESULTS.md) asks whether a learned policy beats a random stopping schedule at similar mean cost. It uses 123 MATH-500 questions, two seeds and three policies on Apple M5 with MPS FP16. The learned policy answered 102 of 246 attempts correctly and the random rule answered 101. The paired 95% interval for the difference spans −3.66 to +4.47 percentage points, so a learned advantage remains uncertain.

Run `python3.11 scripts/summarize_replication.py` to check all 738 graded attempts. The [notebook](../evaluation/replication.ipynb) recomputes intervals by resampling questions with both seeds together. The [four cohort reports](../results/README.md) cover 373 distinct test questions in total, including this replication. Keep these studies separate from the full benchmark results above.
