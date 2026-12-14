# Batch8 cost optimization: CPU stage and proposed compute

2026-11-11, branch`panfeng-jiang`. This stage starts no GPU and changes no published
evaluation. The existing cumulative USD55 authorization remains unchanged.

**Historical CPU-stage plan:** the user subsequently replied“继续” toStageA's
explicitUSD5 proposal. StageA is now authorized up to cumulativeUSD60 and has
started; StageB remains unapproved. See[the frozen StageA protocol](BATCH_TAIL_STAGE_A_PROTOCOL.md)
for the actual new training and small smoke design. The original proposal below
is retained to preserve its spending gates and scope.

## Objective and present bottleneck

The requested outcomes are: lower GPU dollars **and** mean time at the same
accuracy; higher accuracy at the same dollar budget; and a better attainable
accuracy surface when money and time are constrained together. These are the
three evaluation targets, not promised positive results.

The existing backend already releases each finished generation immediately.
Within a block, mean request completion time and allocated batch wall time are
different. The latest primary reduced tokens15.97% and mean time14.23% but GPU
cost only2.75%. The0.75 policy returned requests faster yet held the GPU longer
than1/1. Restart/long-continuation/final-answer interactions and prediction error
therefore matter; simply increasing token caps does not address physical cost.

## Implemented locally

- A separate19-feature cost model extends the original seven features with
  top-two token load, dispersion, tail gap, bounded continuation/finalization
  proxies and mixed-action interactions. All features use only current causal
  predictions and proposed actions. Proxies are not future token measurements.
- The model learns paired same-question/same-repeat resource differences.
  Four grouped resource folds hold out all contexts of an eight-question block;
  three inner resource folds calibrate empirical one-sided error buffers.
- A bounded deterministic planner searches action combinations under predicted
  accuracy, dollars and latency constraints. It retains reference/uniform plans,
  includes feature/planning overhead and records infeasible fallbacks. The old
  per-request token-dominance pruning is invalid for these features and is not
  used. Search is exact up to three requests; batch8 uses a beam and has no
  global-optimality claim.
- Both a point-quality floor and a risk-adjusted floor are evaluated locally.
  Neither is a statistical guarantee of equal deployment accuracy.

Inputs are only the original128 **training** questions/608 resource contexts,
their cached LoRA OOF action predictions and the frozen value model. No fresh
confirmation outcome file enters fitting. The upstream encoder is not retrained
inside resource folds, and model selection/replay reuse training data: these are
development diagnostics, not nested whole-pipeline or independent results.

| Four-fold resource diagnostic | Original7-feature absolute model | New19-feature paired model |
| --- | ---: | ---: |
| Batch-wall difference RMSE | 11.7454s | 10.0855s |
| Mean-latency difference RMSE | 2.5364s | 2.2877s |

This is about14.13% lower batch-wall difference prediction error and9.80% lower
latency-difference prediction error. It is **not**14% lower measured inference
cost. The risk-adjusted accuracy floor still falls back on all16 blocks, so it
does not yet yield a useful new deployment policy. The point-floor ablation also
fails to preserve training MC accuracy. More reliable action-gain learning is
needed alongside cost prediction; the conservative fallback must not be sold as
an efficiency improvement.

See[development report](../artifacts/batch-tail-voc-20261111/development/DEVELOPMENT_REPORT.json)
and[resource model](../artifacts/batch-tail-voc-20261111/development/resource-model.json).
The current-policy replay retains its all-training resource calibration while
the new policy uses grouped heads. Their replay comparison is diagnostic, not a
matched independent experiment. New mixed-plan GPU cost/latency is unmeasured.

## Compute proposal: stage the spending

The official regional catalog was refreshed today and saved with the selected
SKU verification. Singapore`g2-standard-4` is one NVIDIA L4 with24GB GPU memory,
4vCPU and16GiB host RAM. The checked rate isUSD0.872018928/hour for GPU+CPU+RAM;
GPU alone isUSD0.6909216/hour. UseUSD1.10/hour for conservative runtime protection.
Disk/network/loading/idle and shutdown must also fit the allowance. Hardware
specs:[Google documentation](https://docs.cloud.google.com/compute/docs/accelerator-optimized-machines).
Pricing:[Google pricing](https://cloud.google.com/products/compute/pricing/accelerator-optimized),
[today's regional verification](../artifacts/batch-tail-voc-20261111/PRICE_VERIFICATION.json).

| Proposed stage | Compute | New allowance | Deliverable/gate |
| --- | --- | ---: | --- |
| A. Action-gain retraining and batch calibration | One L4, at most4 allocated hours | **USD5** | Collect a small new training-only paired action set with mixed resource contexts; refit the lightweight controller and cost calibration; complete a small same-question smoke evaluation. Require useful nonfallback decisions and maintained observed quality before expansion. |
| B. Fresh three-experiment confirmation | Same L4, at most12 allocated hours | **USD15 more**, conditional onA | Target256 fresh questions, two seeds and roughly8–10 registered controls/settings. Final suite size must be locked from training-side timing before any new test generation. Include proper prior-method comparisons only after implementation/config audit; if they do not fit, quote their additional run separately. |

StageA reservesUSD4.40 for four hours at the guard rate plusUSD0.60 for storage,
network and shutdown. StageB reservesUSD13.20 for twelve hours plusUSD1.80. These
are **maximum planning allowances**, not guaranteed runtime or quality gains.
The protected experiment design must fit a whole cohort; partial favorable test
results are not promoted. If training diagnostics remain unpromising, stop after
A rather than automatically spendingB. No A100/H100 or full solver pretraining is
required. Reuse the frozen Qwen3-0.6B solver and train its separate controller;
additional action-gain labels, not a larger solver alone, are the first need.

Starting from cumulative conservative planningUSD53.404725, spending the fullA
allowance would reachUSD58.404725; A+B would reachUSD73.404725. A possible rounded
cumulative ceiling isUSD60 forA, thenUSD75 only after a further instruction forB.
**Neither increase is currently authorized.** No new allocation was requested,
and no change was made to the old USD55 launch guards. The retained original
disks can still accrue storage charges, so reconcile expenses again before any
paid launch. Credit balance and final invoice are not verified by SKU prices.

The proposal-paper comparison remains a separate implementation obligation.
[Baseline status](BASELINE_COMPARISON_STATUS.md) explains why Fixed512 is not an
external model and why current gains cannot be attributed to beating either
paper. Both papers already address computation; full original-backbone replication
is outside the small pilot quote.

## Evidence required before a paper claim

Freeze training selection, controller weights, methods and test bank before
opening outcomes. Keep actual measured points distinct from mixtures/fits. For
the three experiments, include all strong baselines and paired intervals, keep
unreachable budgets, and report uncertainty around matched accuracy rather than
equating two sample scores with population equality. More seeds, larger samples,
official test/MATH-500 and additional backbones are needed after a successful
pilot. The earlier81.25%/large-savings preview was16 training questions and is
not an independent result to reproduce by selecting a favorable subset.

## Local reproduction

```sh
PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  outputs/tradeoff-plot-env/bin/python -m scripts.develop_batch_tail_cost \
  --output outputs/new-batch-tail-development
PYTHONPATH="$PWD" outputs/tradeoff-plot-env/bin/python -m unittest discover -s tests -q
```

The output destination must not already exist. The published source/model/raw
artifacts from previous studies remain unchanged. No new online accuracy result
is claimed in this CPU stage.
All232 local unit checks pass. The
[validation record](../artifacts/batch-tail-voc-20261111/VALIDATION.json) verifies
source/input hashes and cost/value model compatibility. The
[machine-readable budget proposal](../artifacts/batch-tail-voc-20261111/PROPOSED_COMPUTE.json)
records both stages as unapproved and leaves the current launch guards unchanged.
