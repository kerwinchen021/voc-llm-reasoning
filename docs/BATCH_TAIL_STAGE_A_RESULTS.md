# Batch8 StageA: completed training and fresh32-question pilot

2026-11-11 · branch `panfeng-jiang` · no new GPU remains running.

This pilot completed successfully as an experiment but **did not establish an improved accuracy–cost–time frontier**. The registered primary fell back to the reference action on all four batches. Relaxing the predictive money cap enabled adaptive actions, but a badly underestimated restart tail erased the dollar benefit. The negative result and all controls are retained.

## Work completed

One temporary L4 in `asia-southeast1-c` collected 128 new GSM8K fitting questions: 320 eight-question resource contexts and 2,560 action outcomes. Every block used the same frozen prefixes for two repeats of six uniform actions and eight mixed contexts. Unsuccessful answers were retained. Runtime alone fixed the training size, and runtime alone authorized the complete fresh32 measurement.

The previous512 fitting questions plus these128 formed a640-question controller training set. Four held-new-question fits and one final fit each ran four epochs. Rank8/alpha16 q/v LoRA plus the64-unit head updated1,216,850 parameters; the pinned FP16 Qwen3-0.6B answering solver remained frozen. The loss combines BCE, cost Huber, paired action-minus-reference gain MSE and gain-sign ranking, with fixed weights and seeds. A19-feature paired physical batch-cost model and empirical resource buffers were recalibrated from training-side OOF values. This is not nested validation of the entire learned representation/resource pipeline.

Old and new learned controllers both used one exact-prefix BF16 encoder forward over eight sequences. Fixed policies had no encoder work. All generation, tools, known prefix, feature and CPU-control time inside each measured batch were charged. GPU dollars amortize full allocated batch seconds over its eight questions; response latency retains each request’s full completion time. Model loading, session idle, storage/network and fitting are session costs, accounted separately.

## Same-question measurements

All10 configurations completed the same32 fresh train-split-held-out questions in40 batches/320 requests, with zero runtime errors. This is a development pilot, not official GSM8K-test or MATH-500 confirmation. Prior cohorts are not pooled. The prior LoRA comparator is an internal saved controller under the shared batched encoder, not an external paper baseline.

| Configuration | Correct /32 | Accuracy | GPU USD /1,000 | Mean response seconds | Fallback batches /4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed_0 | 18 | 56.250% | 0.688496 | 13.4300 | — |
| Fixed_128 | 20 | 62.500% | 0.544463 | 15.3646 | — |
| Fixed_512 | 22 | 68.750% | 0.727618 | 22.4545 | — |
| Fixed_1536 | 25 | 78.125% | 1.286854 | 30.1167 | — |
| FixedVerify512 | 20 | 62.500% | 0.736115 | 21.9499 | — |
| PublishedLoRA_budgeted_1 | 23 | 71.875% | 0.909937 | 21.1388 | 0 |
| TailVoC_point_cost_0.9 | 22 | 68.750% | 0.724342 | 22.2978 | 4 |
| TailVoC_point_cost_1 | 21 | 65.625% | 0.730057 | 22.5596 | 4 |
| TailVoC_point_cost_1.1 | 22 | 68.750% | 0.905176 | 20.7998 | 0 |
| TailVoC_risk_cost_1 | 22 | 68.750% | 0.722914 | 22.3609 | 4 |

The predeclared point-floor1/1 primary versus Fixed512 has accuracy difference-3.125pp, GPU saving-0.3352% and time saving-0.4684%. The descriptive common-block95% ranges are[-9.375,0]pp,[-1.2994,+0.5094]% and[-1.3826,+0.2274]%. Only four blocks and one serving repeat support these summaries; they do not establish population equality or noninferiority.

All32 primary actions were CONTINUE512. The only discordant answer (`gsm8k:train:6369`) also had a different regenerated checkpoint. Whole-policy measurements regenerate checkpoints online; no mismatched questions were removed or retried. Consequently the one-answer difference must not be attributed solely to the learned action policy or described as proven solver-training degradation.

## The requested three experiments

| Experiment | Result against all six measured controls |
| --- | --- |
| 1. Matched accuracy | New family maximum68.75%;75% is unreachable, while the baseline expected-mixture frontier reaches75%. No matched75% savings can be claimed. At the registered60% target the new family requires32.78% more GPU dollars and42.55% more time. |
| 2. Same money or time | Under Fixed512’s$0.727618/1,000 cap:68.75% versus68.75%,0pp. Under its22.4545s time cap:68.75% versus72.7909%,-4.0409pp. The latter has96.75% bootstrap reachability, so no unconditional95% interval is reported. |
| 3. Both caps | Under both Fixed512 caps: sample frontiers68.75% versus68.75%, numerically0pp. Joint bootstrap reachability86.09%; this is not a demonstrated population tie. |

Frontiers are input-independent expected mixtures of measured configurations. Their interpolated values, dense contour grids and linked-cap paths are not additional measured policies. Switching/loading overhead is excluded from those exploratory mixtures. No preferred loss function or imposed U shape is used. New-family accuracy is nearly flat across these settings, so its measured surface cannot support a rich curved accuracy contour or a superiority claim. Four fixed continuation points are insufficient for the registered minimum-five-point curve fit, which was skipped.

[Download the three-experiment table and six numeric CSV tables](../artifacts/batch-tail-stage-a-20261111/tables/three-experiment-summary.md). All10 measurements and figure geometry are also exported beside the six figure sets (PNG/PDF/SVG).

![Matched accuracy](../artifacts/batch-tail-stage-a-20261111/figures/experiment-1-equal-accuracy.png)

![Matched budgets](../artifacts/batch-tail-stage-a-20261111/figures/experiment-2-equal-budget.png)

![Joint budgets](../artifacts/batch-tail-stage-a-20261111/figures/experiment-3-joint-resources.png)

## Why the new controller did not win

The0.9-cap, primary1.0-cap and risk-floor variants each fell back on all four batches. They spent encoder/planner overhead without changing the reference action. Sub1% measured dollar/time differences for these policies are not established adaptive-policy savings. The new primary’s encoder averaged0.259s/batch and controller0.062s; warm new variants were near0.143s and0.062s. This run does not independently measure the previous serialized feature backend, so an8× encoding speedup is not claimed.

The1.1-cap policy had zero fallback batches and matched Fixed512’s observed22/32 answers, saving7.3689% mean time but costing24.4027% more. In block0, RESTART512 on `gsm8k:train:2163` generated2,479 action tokens versus845.69 predicted. It was wrong and completed at65.25s, keeping the batch GPU occupied while other requests finished sooner. Full batch wall was65.249s versus30.378s predicted. This is direct evidence that mean-length/action-cost predictions and the current empirical buffers do not adequately protect mixed-plan tail cost. It is one diagnostic example, not a universal error bound.

Training-only question-OOF accuracy-maximization scored82.03125% versus Fixed512’s77.34375% on the two-repeat MC labels, but chose CONTINUE1536 on118/128 questions. That diagnostic demonstrates predicted preference for longer reasoning, not cheap deployable improvements. Its finite-rollout hindsight maximum90.625% is optimistically biased by maximizing over noisy action means and is not a true or physical-cost oracle.

![Actual allocation and response-time components](../artifacts/batch-tail-stage-a-20261111/figures/batch8-resource-breakdown.png)

## Preservation, audit and expense

Executed GPU source: `1aa43af10099889176b674f3c496bbef363e7201`. The answering-solver core SHA256 remains `6942cb5a2ed975e819e4248862a4373b5b727017eaee0f283d173a10a508dfe7`. Frozen model weights, causal choices and features were pushed in `f8e5abfcb31da78931abeb2fd3b5e954950edcf5` before local import of fresh outcomes. The opaque downloaded archive SHA256 is `178a2af3055a1db4d3b31c374bdf2caae58fe6421042f1729bda40008c5c9c15`.

The audit reproduced official-data grades for2,560 training,80 timing and320 fresh-smoke outcomes; verified neural tensors, optimizer parameter membership, four-epoch history, folds, causal action replay, engine token/request traces, full physical resource accounting, source/price and allocation hashes. Maximum reproduced OOF probability error was9.01e-8, token error0.000106 tokens, calibration error2.14e-14 and deployment prediction difference4.55e-13. All raw bytes stayed unchanged. Six rendered PNGs were visually checked, with PDF and SVG companions.

The provider allocation lasted10,963 rounded seconds. Conservative new-stage planning wasUSD3.949806; cumulative planningUSD57.354530, including oneUSD0.60 reserve. GPU-only catalog allocation estimate isUSD2.104048; full GPU/CPU/memory catalog estimateUSD2.655540. These are distinct from per-query serving figures and from actual invoices or coupon balance. The authorized incrementalUSD5 and cumulativeUSD60 limits were respected. StageB never started.

After pushing complete results in `3127470`, the newly created temporary VM,100GB boot disk and copied environment image were deleted and independently confirmed absent. Both original VMs remain TERMINATED with their original100GB disks, with no restart. No running instance, pending operation or pilot network residue remains. See[cleanup verification](../artifacts/batch-tail-stage-a-20261111/CLEANUP_VERIFIED.json). Retained original disks still incur storage charges.

## Next work and compute gate

First use the existing training/OOF data for CPU diagnostics: separate “no action meets predicted quality” from “no quality-preserving plan meets predicted resources”; fit and validate upper-tail action-length/batch-wall risk on training-side groups; and make the fallback comparison charge known controller overhead consistently. Preserve the quality/time/money constraints as explicit measurable goals rather than loosening them until a favorable plot appears. A learned compute gate should be able to use Fixed512 directly when expected controller benefit cannot cover its cost.

Then freeze a revised policy before new held-out outcomes. Reuse the cached640-question fitting set and measure at least64 new questions with all strong controls and repeat timing, retaining restart/finalization tails. One L4 for up to3 hours at the currentUSD1.10/hour guard plusUSD0.60 reserve requires a proposed **new allowance of at mostUSD4** (cumulative planning ceiling aboutUSD61.36). It is an estimate, not an assurance that a larger paper experiment fits. No additional GPU or StageB has been started; another allowance must be explicit.

The full paper also needs confidence stopping, faithful or clearly labeled same-backbone adaptations of the proposal papers, MATH-500, larger independent samples and more controlled budget points. That scope is separate from this pilot. See[baseline status](BASELINE_COMPARISON_STATUS.md) and[the Chinchilla experiment mapping](COMPUTE_OPTIMAL_EXPERIMENT_MAPPING.md).

## Reproduce the local report from preserved data

Use the dependencies of the existing project/plot environment. These commands run CPU audits and reports only; they do not allocate a GPU. Use a new empty destination for table/figure regeneration, because exporters reject accidental overwrite.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m scripts.audit_tail_stage \
  --root artifacts/batch-tail-stage-a-20261111/run \
  --choice-seal f8e5abfcb31da78931abeb2fd3b5e954950edcf5 \
  --official outputs/pinned-gsm8k/train.parquet --output /tmp/tail-audit.json
python -m scripts.analyze_tail_stage --audit /tmp/tail-audit.json \
  --root artifacts/batch-tail-stage-a-20261111/run --samples 10000 --output /tmp/tail-analysis.json
python -m scripts.export_joint_v2_tables --analysis /tmp/tail-analysis.json \
  --audit /tmp/tail-audit.json --output /tmp/tail-tables-new
python -m scripts.plot_joint_v2 --analysis /tmp/tail-analysis.json --output /tmp/tail-figures-new
```

The canonical audit, analysis, model/source hashes, raw outcomes and validation record are under[the StageA artifact directory](../artifacts/batch-tail-stage-a-20261111).
