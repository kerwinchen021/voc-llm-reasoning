# Value of Computation

**Counterfactual Action-Value Learning for Efficient LLM Reasoning**

COMSE6998-007 | Fall 2026 | Course project

Private repository: [kerwinchen021/voc-llm-reasoning](https://github.com/kerwinchen021/voc-llm-reasoning).

## Project Goal

Train a lightweight Value-of-Computation (VoC) Controller that chooses STOP,
CONTINUE, VERIFY, or RESTART based on the current reasoning state and remaining
budget of a frozen LLM. Study whether it improves the accuracy-cost tradeoff.

The proposal includes three baselines: fixed-budget CoT, confidence-based early
stopping, and budget-matched metacognitive control.

## Follow-up on 50 additional hard MATH-500 questions

On 27 new Level 4 and 23 new Level 5 questions, frozen VoC scored 46.0% and fixed RESTART scored 47.0%.
The controller chose a different action on 9 of the 50 problems. Its mean cost difference relative to RESTART was
-21.05 generated tokens and -0.295 solver seconds per question, including measured controller overhead.

The new cohort is reported separately. Combined with the 26 hard problems from the original sample, the 76-question hard subset scored 51.3% for VoC and 52.6% for fixed RESTART.
[Hard-question results, uncertainty and per-question scores](artifacts/zc-math-hard50/README.md) · [Sampling protocol](docs/ZHUOWEI_HARD50_PROTOCOL.md)

## MATH-500 evaluation on 50 questions

We ran Qwen3-0.6B on a local Mac GPU on the same 50 test questions for every method.
The first 10 are the pilot below. The other 40 were selected before their scores were observed.

| Method | Correct outcomes | Accuracy | Generated tokens per question | Solver seconds per question |
| --- | ---: | ---: | ---: | ---: |
| Fixed-budget CoT, 256 tokens | 29/50 | 58.0% | 995.8 | 25.87 |
| Fixed-budget CoT, 768 tokens | 26/50 | 52.0% | 1,346.2 | 35.98 |
| Confidence-based early stopping | 57/100 | 57.0% | 1,253.5 | 32.75 |
| Single-call SelfAssess | 59/100 | 59.0% | 1,400.7 | 36.50 |
| Frozen VoC Controller | 61/100 | 61.0% | 1,456.0 | 37.22 |

Fixed-budget CoT produces one answer per question. Each decision policy commits to an action
and is scored on two sampled outcomes per question. The 100 outcomes therefore share 50 questions.
Costs include reasoning, final answers and the measured overhead of the selected policy. The controller
chose RESTART on 46 questions. A fixed RESTART rule also achieved 61.0%, using 1,470.7
generated tokens per question compared with 1,456.0 for the controller.

[Full report, accuracy–cost plot and oracle diagnostics](docs/ZHUOWEI_MATH50_RESULTS.md) ·
[Per-question results](artifacts/zc-math50/per_question.csv) ·
[CPU reproduction](artifacts/zc-math50/REPRODUCE.md)

## MATH-500 fixed-budget pilot

On November 9, 2026, we ran frozen Qwen3-0.6B locally on an Apple GPU (MPS, FP16).
We selected 10 MATH-500 test questions with seed 42 and ran each question once at
each reasoning budget. Both budgets allowed up to 4,096 additional tokens for the final answer.

| Reasoning budget | Correct | Total generated tokens | Tokens per question | Total solve time | Seconds per question |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 256 tokens | 8/10 (80%) | 10,041 | 1,004.1 | 287.3 s | 28.7 |
| 768 tokens | 6/10 (60%) | 16,180 | 1,618.0 | 473.9 s | 47.4 |

Generated tokens include both reasoning and the final answer. Solve time covers both
generation calls and excludes model loading and grading.

Both budgets answered six questions correctly and missed two. The 256-token budget
alone solved the remaining two. At 768 tokens, the model gave the wrong value for
`precalculus/697` and reached the final-answer cap on `intermediate_algebra/776`
without submitting an answer, which counted as incorrect.

<details>
<summary>Results for each question</summary>

| MATH-500 test ID | 256 result | Tokens | Seconds | 768 result | Tokens | Seconds |
| --- | --- | ---: | ---: | --- | ---: | ---: |
| `precalculus/697` | Correct | 774 | 24.4 | Incorrect | 1,254 | 34.6 |
| `algebra/101` | Correct | 588 | 15.6 | Correct | 1,071 | 29.8 |
| `geometry/178` | Correct | 723 | 18.6 | Correct | 1,036 | 27.9 |
| `precalculus/117` | Incorrect | 1,758 | 51.3 | Incorrect | 1,923 | 57.4 |
| `precalculus/1105` | Correct | 581 | 15.1 | Correct | 1,016 | 27.9 |
| `geometry/456` | Correct | 447 | 11.5 | Correct | 1,031 | 28.1 |
| `algebra/791` | Incorrect | 828 | 22.4 | Incorrect | 1,700 | 48.3 |
| `number_theory/234` | Correct | 754 | 20.1 | Correct | 1,183 | 32.6 |
| `precalculus/24313` | Correct | 587 | 15.3 | Correct | 1,102 | 30.6 |
| `intermediate_algebra/776` | Correct | 3,001 | 92.9 | No final answer | 4,864 | 156.6 |

</details>

To reproduce the pilot from the repository root, use the pinned model and dataset in
`configs/math500_full_answer_eval.json` and choose a fresh output directory.

```bash
python -m pip install -e '.[hf,math]'
python -m voc_baseline --config configs/math500_full_answer_eval.json --limit 10 --output outputs/math500-pilot-10
```

## Current Status

For MATH-500 evaluation commands and the counterfactual supervision ablation, see
[Zhuowei's evaluation guide](docs/ZHUOWEI_EVALUATION.md).

**Refinement complete — training-side CV, no new independent test:**
100 fresh training questions produced 1,312 additional paired action rollouts.
The 200-question nested-CV controller shows a visible cost/accuracy exchange:
λ=.2/.4/.8 save 11.69%/23.60%/31.66% full generated tokens, with 2/2.75/4.5 pp
lower accuracy than Continue. All six prices share the same model heads.
These costs are generated-token proxies; this stage has no new solo-latency test.

The prespecified λ=.1 point saves only 4.19% and loses 1 pp accuracy; its same-budget
gap against four fixed-rule mixtures is −.476 pp. The predeclared gate failed,
so **no new independent test ran; the 50 reserved questions remain unused**.
[Full results](docs/CROSSFIT_REFINEMENT_RESULTS.md) ·
[Raw data / models / CSV](artifacts/crossfit-refinement-20261109/) ·
[CPU reproduction](docs/CROSSFIT_REFINEMENT_REPRODUCIBILITY.md)

![200-question training-side nested-CV trade-off, not independent testing](artifacts/crossfit-refinement-20261109/development-analysis/crossfit-development-zh.png)


The [gain/cost study](docs/GAIN_STUDY_RESULTS.md) is complete: **100 training/calibration
questions / 1,292 rollouts**, **50 primary test questions / 336 rollouts**, plus
**100 supplementary questions / 642 rollouts**. Frozen Qwen3-0.6B uses complete
4096-token final answers. All 2,850 saved lightweight-controller decisions,
official grading and token/seed/model seals reproduce. There are **24 policy
points on one backbone**, rather than 24 different LLMs.

**The prespecified λ=0.1 controller did not improve the primary frontier.**

| Evaluation | VoC λ=0.1 accuracy / tokens | Continue accuracy / tokens |
| --- | ---: | ---: |
| Primary, 50 questions | 61.00% / 1008.09 | 66.00% / 977.93 |
| Supplementary, 100 | 70.00% / 1004.27 | 69.50% / 911.17 |
| Pooled supplementary, 150 | 67.00% / 1005.54 | 68.33% / 933.42 |

The primary same-budget gap against **all baseline mixtures** is −6.00 percentage
points (exploratory 95% interval −15.00 to −0.89). The pooled λ=0 point reaches
69% / 962.80 tokens, but its same-budget +0.67 pp interval is −4.67 to +3.59.
It is not a replacement primary result or reliable superiority evidence.

**Accuracy and token use relative to fixed Continue**

Across the 150 pooled questions, λ=.8 used 47.7% fewer generated tokens and
scored 4.33 percentage points lower than Continue. It chose Stop on all 150
questions and matched fixed Stop on accuracy and mean generated tokens. At λ=0,
the controller used 3.1% more tokens and scored 0.67 percentage points higher.
The uncertainty interval for that gain includes zero. In the figure, moving right
indicates larger token savings and moving up indicates higher accuracy.

![Token savings and accuracy changes on 150 pooled questions](artifacts/gain-study-20261109/decision-views/pooled/tradeoff-decisions-zh.png)

[Primary 50-question results](artifacts/gain-study-20261109/decision-views/primary/tradeoff-decisions-zh.png) ·
[Supplementary 100-question results](artifacts/gain-study-20261109/decision-views/supplementary/tradeoff-decisions-zh.png) ·
[Controller refinement protocol](docs/CROSSFIT_REFINEMENT_PROTOCOL.md)

**Primary endpoint: accuracy–cost frontier and accuracy gap at the same budget**

![Primary 50-question inference trade-off](artifacts/gain-study-20261109/analysis-primary/inference-tradeoff-tokens.png)

**Supplementary pooled analysis: original primary endpoint retained separately**

![Supplementary pooled 150-question inference trade-off](artifacts/gain-study-20261109/analysis-pooled/inference-tradeoff-tokens.png)

**Same-quality costs at predeclared targets**

![Supplementary pooled equal-quality inference costs](artifacts/gain-study-20261109/analysis-pooled/same-quality-cost.png)

At 60% target accuracy the pooled token saving is 0%; 70% and 80% are unreachable
and remain N/A. All λ points, negative results and infeasible resamples are
retained. Lines are exploratory test-estimated policy mixtures. Deployment
cost includes the shared prefix and full control overhead; **training costs
are separate**. [Measured-latency view](artifacts/gain-study-20261109/analysis-pooled/inference-tradeoff-latency.png),
[all raw data / PNG / PDF / SVG / CSV](artifacts/gain-study-20261109/),
[CPU reproduction](docs/GAIN_STUDY_REPRODUCIBILITY.md), and the
[English manuscript](docs/PAPER_DRAFT.md) are available.

The report includes pre-unblinding CountsOnly/NoVerify replays, saved-value
ranking/oracle diagnostics, truncation/format failures and research next steps.
No reliable verification correction benefit or universal model superiority is
claimed. [Recent related work](docs/RELATED_WORK_AUDIT.md) already studies
cost-aware and counterfactual control.

Both project VMs are **TERMINATED**; temporary NAT/router and the download
service are removed. Refinement used 3345.214 allocated T4 seconds, including
startup, idle, archiving and shutdown. Combined with earlier current-round work,
the rounded cumulative allocation is 21737 seconds (6.0381 hours), below 28800.
The unchanged USD10 earlier-work reserve plus USD1/hour and USD2 network/storage
reserve gives a **USD18.04 planning envelope**, not an invoice or billing guarantee.
Retained boot disks continue to incur storage costs. No further GPU run is active.

### Completed 30-question study

The [30-question independent study and training-investment comparison](docs/TRADEOFF_TEST30_RESULTS.md)
is complete: **196 held-out action rollouts**, plus **130 additional training
rollouts** extending the same 20 training/calibration prefixes from two to four
repeats. All runs completed without runtime errors. Models and test choices were
sealed before inspecting scores, with a pre-unblinding registry pushed to this branch.

The new λ=0.1 controller uses **29.3% fewer generated tokens than Continue**, but
its original-score accuracy is **63.3% versus 71.7%**. A separately labeled post-hoc
numeric-format audit gives **68.3% versus 73.3%**; its same-budget advantage over
fixed-rule mixtures is +1.60 percentage points with a −2.95 to +4.48 exploratory
95% interval. **A reliable frontier improvement has not been established.** All
policies, negative results, original labels and sensitivity results are retained.

![Frozen strict-scoring accuracy–cost comparison](artifacts/compare30-20261109/analysis/tradeoff.png)

The report includes standalone PNG/PDF/SVG figures, training-label investment,
source/seed/completeness audits, reproducible CPU fits, and the next research steps.
Both cloud VMs were stopped and temporary NAT/export services removed at that
study's completion. The completed gain/cost run above also used and stopped the T4 Spot VM; retained boot disks
still incur storage charges and final billing is pending. Confidence and a
single-call self-assessment baseline were evaluated in the gain/cost study.
Evaluation on all 500 MATH-500 questions remains open,
along with the metacognitive-search reproduction, multi-budget/multi-step control
and proposal-wide ablations.

### Earlier development evidence

Two real T4 Spot development pilots have completed on the same 20 GSM8K
training questions. The [full-answer + Verify v2 rerun](docs/PILOT_20_V2_RESULTS.md)
produced **130 paired rollouts, all gradable and EOS-terminated**, and a retrained
CPU controller. Action accuracies were STOP 75%, CONTINUE 85%, RESTART 70%;
VERIFY was 90% on only five eligible questions, matching CONTINUE on that subset.

Raw data, controller artifacts and [the first pilot report](docs/PILOT_20_RESULTS.md)
are checked in. These results do **not** establish independent learned-policy or
accuracy–cost improvements. The independent follow-up above did not confirm the
promising calibration replay. See [Panfeng's progress log](docs/PANFENG_PROGRESS.md).

An [offline trade-off analysis](docs/TRADEOFF_RESEARCH_PLAN.md) now includes full
checkpoint costs, fixed-policy randomized-mixture frontiers, question-bootstrap
intervals, nine cost-weight controller fits, and training-cost amortization
scenarios. The promising 7-question calibration replay is **not independent test
evidence**. Results and standalone plots are in
[the analysis archive](artifacts/tradeoff-dev20-20261108/). No extra GPU inference
was run for this analysis.

```bash
python3 -m voc_controller tradeoff \
  --input artifacts/long20-v2-20261109/collection \
  --output outputs/tradeoff-local-001 --fit-controllers
```

## Quick Start

Use Python 3.10+; Python 3.11 is recommended. From the project root, run:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[hf]'
python -m voc_baseline --config configs/gsm8k_smoke.json --output outputs/gsm8k-dev-001
```

The first run downloads the model and dataset. To check one problem first,
add `--limit 1` to the last command.

The default configuration uses Qwen3-0.6B on 20 GSM8K training problems with
reasoning budgets of 512 / 1024 / 2048 tokens and up to 128 additional answer
tokens. This is a legacy smoke configuration: the pilots found the 128-token
answer cap inadequate. Use the full-answer 4096-token protocol in
`configs/controller_long20_v2_data.json` when preparing the next experiments.

Outputs are saved in `outputs/gsm8k-dev-001/`: use `summary.csv` for aggregate
results and `records.jsonl` for individual outputs. Choose a new output directory
for each run. More commands are available in the [run guide (Chinese)](docs/BASELINE_ZH.md).

## Suggested Team Responsibilities

| Member | Area | Main Tasks |
| --- | --- | --- |
| Wenhe Ma (wm2544) | Model, data, and inference | Run the model and fixed-budget baseline; later support checkpoints and execution of all four actions. |
| Panfeng Jiang (pj2479) | Rollouts and Controller | Sample different actions from the same prefix, construct action-value targets, and train the lightweight Controller. |
| Zhuowei Chen (zc2858) | Baselines and evaluation | Implement the other two baselines, check grading, and produce accuracy-cost curves and ablation results. |

Each member owns their module's code and experiments. All three work together on
integration, result analysis, the report, and the presentation. Responsibilities
can be adjusted to match individual strengths.

## Development Plan

1. **Run the baseline:** Use a small set of GSM8K training problems to produce an initial accuracy-cost results table.
2. **Build the Controller:** Start with paired STOP / CONTINUE sampling and action-value learning, then run an end-to-end comparison.
3. **Complete the experiments:** Add VERIFY / RESTART and the other two baselines, evaluate on GSM8K and MATH-500, and write the report.

Implement these stages incrementally. Calibration, oracle regret, and the three
ablations from the proposal remain in the [alignment checklist](docs/PROPOSAL_ALIGNMENT.md).
Document any implementation simplifications in the report.
See the [development plan (Chinese)](docs/PLAN.md) for stage details.

## Experiment Conventions

- Use the same frozen model, problem set, and consistent grading rules across methods.
- Include reasoning and final-answer generation in cost accounting; also count tools, restarts, and Controller overhead when added.
- Adjust settings on training/validation data before evaluating on the test set. Keep failed and invalid answers in the reported statistics.
