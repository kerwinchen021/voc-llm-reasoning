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

## Current Status

An improved gain/cost controller study is now running under the
[preregistered protocol](docs/GAIN_STUDY_PROTOCOL.md). Its 100 fresh training/calibration
questions produced **1,292 paired rollouts**, using **707,278 generated tokens**;
18 new controller artifacts reproduce on the local CPU within **1.21e-14**.
The original runtime rule froze **50 fresh primary test questions / 24 policy points**.
The [training artifacts and pre-unblinding seal](artifacts/gain-study-20261109/)
are saved. Primary generation completed **50 questions / 336 paired rollouts**
with zero runtime/checkpoint errors. A frozen **100-question supplementary**
evaluation is running under the same cumulative runtime allowance; scores
remain uninspected. Original primary results will be reported separately.
The isolated vLLM compatibility probe passed after a compiler-PATH repair;
previous failed/interrupted GPU time remains charged to the same budget.
New performance results are pending. The figures will show inference-cost
frontiers, same-budget accuracy gaps against all baseline mixtures, and
same-quality costs at 60%, 70%, and 80% accuracy. Training costs are separate.
A pre-unblinding supplementary plan can add unused questions only if the
completed primary runtime fits the remaining same cumulative budget. It changes
no models and keeps the original 50-question primary endpoint separately reported.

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
study's completion. The new run above uses the T4 Spot VM; retained boot disks
still incur storage charges and final billing is pending. Confidence and a
single-call self-assessment baseline are now implemented for the new study;
MATH-500, full metacognitive-search reproduction, genuine multi-budget/multi-step
control and proposal-wide ablations remain outstanding.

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
