# Research progress and publication decision

**2026-11-18 13:58 UTC:** v47 is delivered with elementary relative-error boundaries
and three clearly labeled synthetic plots. Empirical model results are unchanged.
The frozen48-question online comparison has not launched because the retained
shared GPU remains in provider Scheduling. Exact current ownership/deadlines are
recorded in `research/stochastic_voc/CURRENT_TASK_STATE.json`. Reserved80 remains
sealed. Verified Softmax/maximization-bias literature further limits novelty;
see `research/stochastic_voc/RELATED_WORK_MAX_BIAS.md`. Publication goals remain
unsupported. Earlier dated text records historical states, not current execution.

**2026-11-18 completed budget-v6 update:** five budgets,4,220 trajectories,45 primary and15 supplementary fits are audited. Deterministic candidates save tokens on32 reused questions, but accuracy intervals include losses. The favorable primary excluded-budget reliability signal is not a validated scaling law. No D96 recipe passes both seed groups. Reserved80 remains sealed; shared61196985 is Inactive and retained. See `reports/P3_BUDGET_V6.md`; manuscript v46 and five actual-result figures are being delivered. Earlier sections remain historical snapshots.

Current cutoff: 2026-11-18 11:45 UTC. Research is active; this filename does not mean the publication objective is complete. The governing objective remains Compute-Optimal Stochastic Metareasoning. The frozen online pilot, expanded development, allocation replay, calibration probes, finite-head regret probe and optimizer-convergence diagnosis have completed. Five-budget acquisition is running: three conditions are complete and independently checked, the fourth is nearly complete, and policy results have not yet been analyzed.

## Current results

All current comparisons use the frozen Qwen3-0.6B reasoner and original four-action semantics. New Q controllers retain the original five linear heads, ten causal features, target and fitting algorithm. Controller fitting seeds and policies are not distinct pretrained models.

| Same reused 64-question development cohort | Accuracy | Full output tokens |
| --- | ---: | ---: |
| Original 70-question greedy | 75.3906% | 612.24 |
| v3 registered accuracy-qualified wrapper | 75.9365% | 818.49 |
| v4 nested training-side calibration | 75.4163% | 748.36 |
| v5 frozen-Q joint selection | 75.0000% | 583.76 |
| v7 registered fallback | 75.3906% | 612.24 |

The expanded collection contains 320 questions, 4,184 action trajectories and 2,298,228 generated tokens including prefixes, with zero runtime errors. Fifteen original-architecture Q fits and 75 cross-fits completed. More accurate prediction has not produced an efficiency candidate: v3 costs 33.69% more tokens, v4 costs 22.23% more, and v5 saves 4.65% but loses 0.39 accuracy points. These are reused-development results, not independent confirmation.

Five counterfactual allocation methods were replayed at matched reveal-token caps and three repeat orders. Decision-focused versus uniform allocation has +0.26 accuracy points and +5.51 inference tokens at the largest cap, with both paired intervals including zero. All five means remain below the stronger original greedy accuracy. The raw pool was already collected; no prospective GPU acquisition saving is claimed.

The finite-head minimax-regret probe freezes the original Q and tests 24 radius/cost-cap settings using training-side cost cross-fitting. None qualifies, so its registered selection returns original greedy. Every nontrivial setting lowers development accuracy. Randomized minimax regret is established prior work; neither the LP nor bootstrap heads supply a new theorem or a calibrated posterior.

## Mechanism and compute trade-offs

The frozen independent-reference pilot establishes selected-value optimism on its sampled prefixes but not a stochastic remedy. Expanded development also fails a training-scale recommendation check: mean utility regret 0.00456 exceeds always-greedy 0.00319 and the best fitting-grid constant 0.00431. No predictive scaling law is established.

An additional no-fit decomposition independently checks 726 action-minus-STOP contrasts. On reused development, utility-gap RMSE is 0.2671; the accuracy component derived from Q and predicted costs has RMSE 0.2675, while the token component weighted by the original 0.1/1024 coefficient has RMSE 0.0122. Its squared error is only 0.208% of utility MSE. The exact cross term is retained; this is an algebraic diagnostic, not a causal attribution percentage.

Estimated four-repeat reference-mean variance is 47.64% of observed utility MSE on that cohort. After variance subtraction, MSE remains 0.03736, with descriptive problem-bootstrap interval [0.01464, 0.06553]. This suggests both residual value-estimation error and substantial finite-reference noise. Raw rollout variance is not interpreted as epistemic uncertainty. No policy is selected from this diagnosis.

A training-only optimizer diagnosis then refines twenty existing linear heads toward the same original objective with L-BFGS-B. All solvers converge and independent gradient reconstruction passes. The original70 model's reused64 accuracy changes from 75.3906% to 75.0000%, with full tokens increasing from 612.24 to 613.38. Three expanded256 fits gain no accuracy and change very few choices. Incomplete numerical optimization is therefore not supported as a useful remedy in these checks. This does not isolate representation capacity as the unique cause. The diagnostic's action-weighted RMSE and the preceding question-weighted decomposition use different aggregations and must not be equated.

No candidate currently supports a matched-accuracy deployment break-even calculation. Batched research acquisition time is not online service latency, and incomplete historical fitting/search costs are not zero. The main method, predictive rule and joint compute-optimality claims remain unsupported at publication strength.

## Next registered experiment and resources

Actual remaining budgets are 640/1000/2000/4000/4608, with compatible answer caps B−512, a 256-token prefix, 96 training and 32 reused-development questions, and two paired continuations per action. Original-architecture training sizes are 24/48/96 with seeds 42/43/44. Rules fit budgets 640/2000/4608 and are sealed before evaluating excluded budgets 1000/4000. A prelaunch r3 correction clips auxiliary cost estimates to each action's actual cap; it changes neither Q targets nor action execution nor the policy grid. Five-budget extreme-value checks and existing-data probability/cost preflight pass.

The original fitter uses head seed equal to fit seed plus member index, so the primary fit seeds42/43/44 share bootstrap streams. A supplementary check with seeds1042/2042/3042 at the largest training size was registered before inspecting v6 policy outcomes. Its head streams do not overlap, but its questions still do; neither analysis is independent confirmation. The primary source, grid and thresholds remain unchanged.

The retained shared Panfeng instance is 61196985. Our project acquired the released resource and started the registered collection at 10:08 UTC. The authenticated quote is $0.27556/hour and the original deadline is 12:07:54 UTC. If interrupted, preserve the original evidence and recover only unfinished whole-question groups under a separate bounded receipt; do not silently extend the job. Recovery preparation and an existing-data interruption preflight are complete, but no actual recovery has been registered or launched. Retrieve and verify outputs, then Inactivate only when idle. Never destroy the shared instance, disk, environment or cache. Older destruction records below concern a different earlier instance and do not apply to this resource.

BOSS author-source smoke checks and a training-only Qwen prompt/parser probe are prepared. The source is staged in a separate directory, with no GPU probe launched. This is not a reproduction of published model performance. The probe must wait for v6 acquisition/recovery and verified retrieval, then obtain a new shared-resource lease.

The 80 reserved confirmation questions remain sealed. First establish a viable development candidate and fresh online comparison, then assess independent confirmation, actual compute savings, three distinct models and eventually sixteen. The latest delivered private English paper remains v45: main text ends on page 8, full evidence draft 29 pages with 16 figures and 14 tables. The v46 working copy incorporates the audited error and optimizer diagnoses and the actual-budget protocol; no v6 performance values have been inserted. Its first eight pages have preliminary layout review, with final full-document QA and delivery pending real results. Private review site figure 58 and its evidence page are delivered.

Current evidence: `reports/P4_ERROR_BUDGET_DIAGNOSIS.md`, `reports/P4_REGRET_PROBE.md`, `research/stochastic_voc/PUBLICATION_READINESS.md`, `artifacts/stochastic-development-v3/`, `artifacts/stochastic-conditional-calibration-v4/`, `artifacts/stochastic-frozen-calibration-v5/`, `artifacts/stochastic-allocation-replay-v1/`, `artifacts/stochastic-regret-probe-v7/`, and `research/stochastic_voc/budget-study-v6/`.

---

# Historical frozen-controller pilot snapshot

Date: 2026-11-18. Governing objectives: `research/stochastic_voc/PUBLICATION_OBJECTIVES.md`. Neither the Qwen3-0.6B reasoner nor the original five-head linear Q controller was retrained. The preselected main comparison remains reference_c2 versus original unconstrained greedy Q.

## Result and decision

The intended compute-saving target is not met. P1 accuracy changes from 63.89% to 65.28% (+1.39 pp; paired 95% CI [-1.39, +4.17]), while full generated tokens increase from 713.87 to 728.37 (+2.03%) and measured execution-component time increases from 8.868 to 9.046 seconds (+2.00%). No frozen policy improves both pooled accuracy and output-token point estimates. This is not a successful matched-accuracy efficiency result.

Independent P2 diagnoses a genuine issue but does not validate the proposed remedy: greedy selected-Q prediction bias is +0.2221 (CI [0.0404, 0.4122]), yet primary expected utility is -0.0051 relative to greedy (CI [-0.0139, +0.0047]). Expected accuracy changes by +0.036 pp (CI [-0.763, +0.985]); full output tokens increase by 56.09 (CI [10.88, 89.87]), or 9.80%. These are expectations on new continuations of 24 fixed prefixes, not additional online deployment scores or a new question cohort.

## Why this candidate fails

The exact utility decomposition gives relative prediction-error correction 0.0356 and sacrificed predicted value 0.0407. The correction is insufficient. Positive selected-Q optimism alone is therefore not evidence that random action selection improves utility.

Greedy already chooses STOP in 113/144 online episodes and 22/24 reference prefixes. In P1, the primary sampler changes 42 actions; only four switches change correctness, with three corrections and one harm. Every correction changes STOP to CONTINUE and costs extra tokens. The reference sampler redirects probability to more expensive actions on many already cheap prefixes.

In P2, the deterministic mode of the reference probabilities is STOP for all 24 states. It matches the observed greedy accuracy and uses 36.57 fewer tokens (6.39%). The sampler adds 92.67 tokens over this mode for almost no accuracy change. Identical observed correctness and a degenerate [0, 0] empirical interval do not establish noninferiority; this cheap-control signal needs independent online confirmation.

The prior alone, deterministic mode and bootstrap Thompson do not establish a stochastic advantage. Bootstrap Thompson versus greedy has expected utility -0.0087 (CI [-0.0275, +0.0075]) and +67.57 tokens. None is a twelfth frozen P1 online run.

## When is randomness useful?

This pilot does not identify a reliable beneficial regime. All non-singleton validation-defined reliability subgroups have negative primary utility point estimates. High head disagreement (n=10) has -0.0112 utility (pointwise CI [-0.0226, -0.0007]), opposite to a simple high-disagreement/randomize-more rule. That interval is exploratory and unadjusted; it is not a universal negative law. Two positive greedy-action subgroups each have a single question and cannot support a deployment rule.

MATH has more coordinate-range violations and out-of-bounds Q predictions than GSM8K, but these are descriptive coverage checks. A single prefix decision cannot reveal sequential policy-induced distribution shift. Four-draw empirical best-action ranking is noisy: 9/24 apparent greedy ranking errors and 0.8958 split-reference top-action stability do not constitute noiseless oracle regret.

## Next optimization

1. Use separate development problems to improve calibration of incremental action advantages and action-specific token costs. The current legacy Q predicts utility, not token counts; do not borrow the old 1.7B WAPE.
2. Compare deterministic corrections, STOP and prior controls with stochastic policies at validation-matched actual compute. Learn a reliability-to-temperature map only if reliability predicts held-out decision benefit. A larger temperature sweep alone is not the next priority.
3. Preserve four action meanings, but define genuinely compatible continuation/finalization caps before a multi-budget study. Then run nested controller-data scales with complete fitting and collection cost.
4. Validate any T*(D,B,reliability) recommendation on excluded configurations; only then estimate workload-dependent total-cost recommendations under supported accuracy constraints.
5. Add fair external-method reproductions, a third benchmark and distinct base models: initial three, eventually the current model plus fifteen additional models. Do not count eleven policies as eleven models.

The current three main publication claims remain unsupported. A narrow negative diagnostic is now supported; the working title remains the broader research program. No scaling law, break-even workload, global compute optimum or publication acceptance is claimed.

## Reproduction and resources

P1: 48 questions × 3 fresh seeds, 144 states, 461 action forks, 1,584 policy records. P2: 24 preselected exact prefixes × 4 independent continuations per feasible action, 296 rollouts. Local audit passes all 757 trajectories, frozen hashes, decisions-before-generation, token/input/time arithmetic, original grading and disjoint continuation RNG. Runtime errors: 0; invalid answers retained as incorrect: 7 P1 and 1 P2. Complete P1 raw hashes match the interim snapshot.

Research acquisition used 341,520 P1 output tokens plus 186,057 independent action tokens. P2 reuses existing prefixes and does not reacquire them. Deployment-policy costs exclude unchosen research forks but include the prefix, final answer, verification, restart and controller. Original training/calibration collection used 707,278 tokens and 3,307.69 seconds in its historical batched context; historical fit/search costs are missing, not zero.

The authorized Panfeng RTX 3090 instance 61175881 was destroyed after checksum-verified retrieval. HTTP 200 plus a console check confirm removal; unrelated team instances were untouched. Rental/storage estimate is $0.4013; conservative quoted-duration estimate including the two failed destroyed rentals is $0.4669, excluding final network charges and billing adjustments. This is not an invoice. GPU is no longer rented.

Detailed evidence: `reports/P1_STOCHASTIC_POLICIES.md`, `reports/P2_RELIABILITY.md`, `research/stochastic_voc/PUBLICATION_READINESS.md`, `research/stochastic_voc/REPRODUCE.md`, and `outputs/stochastic-vast-v1/retrieved/`.
