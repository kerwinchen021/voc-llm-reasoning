# Effect of paired supervision on the legacy VoC controller

We compared two ways to spend a fixed number of action labels using the archived GSM8K T4 runs. The two fits used the same linear Q controller, λ = 0.1, bootstrap seed 42 and conservative decision rule. The comparison was designed after the archived test outcomes had already been analyzed. It provides exploratory evidence for this controller and cohort.

## Method

1. Group the fitting prefixes by their eligible actions. Shuffle each group by allocation seed and form blocks up to the number of eligible actions. A singleton remainder is unused. For a short block, select as many actions as prefixes and give priority to actions that have fewer eligible fitting states.
2. In each block, the **paired** arm observes all selected actions for one randomly selected prefix. The **single** arm assigns each of the same actions to a different prefix. Both arms use all four existing repeats for every selected label. Only the paired arm has within-prefix ranking pairs during fitting.
3. Keep the seven calibration questions and all their action labels common across arms. Fit on the original training partition and choose actions from the saved reasoning state. Score each choice from its two archived test repeats, averaging within each of the 30 independent test questions.

The allocations use only state IDs and eligibility. Five fixed allocation seeds (11, 23, 37, 53, 71) measure sensitivity to which training labels were available. Each arm receives the same action-specific rollout counts. Pairing trades prefix coverage for multiple actions per prefix. Realized generated-token costs also vary across actions and questions.

## Archived GSM8K replay

| Mean across the five allocations | Paired | Single |
| --- | ---: | ---: |
| Fitting prefixes used (13 available) | 4 | 12 |
| Fitting state/action labels | 12 | 12 |
| Fitting rollout outcomes | 48 | 48 |
| Fitting generated tokens, including shared prefixes | 27,112.2 | 29,166.6 |
| Held-out accuracy | 62.00% | 64.33% |
| Full generated tokens per test question | 592.77 | 639.88 |

The paired arm used 47.11 fewer tokens per question and lost 2.33 percentage points of accuracy. The exploratory 95% paired-question bootstrap intervals for paired minus single were [−85.93, −12.50] tokens and [−4.67, −0.33] percentage points. We averaged the five allocations within each question before bootstrapping. The intervals describe test-question variability conditional on these particular fits. This small pilot leaves uncertainty about the effect on larger training sets and on other controller architectures.

Reported costs count generated tokens, including the full decision prefix and the selected action. The existing archive supplies all inference outcomes. The replay collects no new latency measurements.

[Machine-readable results](../artifacts/zc-counterfactual-ablation/report.json)

## Reproduce on CPU

Run from the project root with Python 3.11. The command validates question membership, disjoint train/test splits, model and action settings, repeated outcomes and seeds before fitting. It writes the report, selected fitting masks and per-question actions to a new output directory.

```bash
python -m scripts.zc_counterfactual_ablation \
  --training artifacts/repeat4-investment-20261109/collection \
  --comparison artifacts/compare30-20261109/raw \
  --output outputs/zc-pairing-001
```
