# Original project plan

The team planned to establish a working baseline before studying how a controller could trade accuracy for computation. The [scope review](PROPOSAL_ALIGNMENT.md) explains how the design evolved. The [results](../results/README.md) document the experiments the team completed.

## Team responsibilities

| Team member | Planned work |
|---|---|
| Wenhe Ma | Model setup, datasets, fixed-budget baseline and action execution |
| Panfeng Jiang | Paired rollouts, action-value labels and controller training |
| Zhuowei Chen | Additional baselines, scoring, comparisons and ablations |

The team shared responsibility for integration, the report and the presentation.

## 1. Establish the baseline

Freeze one model, run a single example, then try three reasoning budgets on a small sample from the GSM8K training split. Check a sample of graded answers by hand. Record accuracy, token counts and elapsed time. See the [fixed-budget guide](BASELINE.md).

## 2. Train the controller

Start with STOP and CONTINUE. Sample alternative outcomes from a shared reasoning prefix to estimate the value of each action after accounting for its cost. Explore value regression, ranking within a prefix, remaining-budget features and uncertainty calibration. Compare the resulting controller with the fixed-budget baseline.

## 3. Compare methods and report limitations

The proposal also considered VERIFY, RESTART, confidence-based early exit and budget-matched metacognitive control. Planned evaluation on held-out GSM8K and MATH-500 questions included accuracy, total cost, action-value calibration and regret against an offline oracle. Proposed ablations covered verification, counterfactual supervision and budget awareness.

Use a common model, grader and accounting convention within each comparison. Choose settings on training or development data and document any simplifications. The [final project overview](../README.md) identifies the deployed policy and the evidence supporting it.
