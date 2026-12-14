# Main paper: three controlled resource experiments

The final empirical narrative has exactly three main experiments: equal
accuracy, equal resources, and jointly varying resources/accuracy. Tokens,
GPU dollars and mean response time are reported separately; the joint dollar/time
surface supplements the token–accuracy relationship.
Historical A/B/C/E studies remain separately labeled evidence or appendices.

**Current status, 2026-11-12:** the22-configuration Advantage A64 endpoint is
audited and all three experiments are in the [A64 results](ADVANTAGE_VOC_RESULTS.md).
It shows exploratory high-quality frontier gains, a negative primary dollar
comparison and baseline-favored low-cost regions. The separate [unchanged-model
B64 replication](ADVANTAGE_REPLICATION_RESULTS.md) is complete and does not
reproduce the gain. Both endpoints are separately retained in the
[46-comparison export](../artifacts/advantage-comparison-20261112/three-experiment-comparison.md). The current
[manuscript](PAPER_DRAFT.md) specifies the five trained actions, all14 controls,
token experiment and measured-cost contours. The design details below describe
the earlier59-configuration batch-aware study and are retained as historical
evidence; they are not the22-configuration registry.

**Historical status, 2026-11-11:** all three independent comparisons are complete and
published in the [64-question results](BATCH_VOC_INDEPENDENT_RESULTS.md).
All3776 grades, choices and resource measurements pass the audit; all174 local
CPU tests pass. The primary controller saves33.53% GPU dollars and27.44% mean
latency, with3.13pp lower observed accuracy. A reliable general frontier advantage
is not established. The separately preserved16-question development preview
is training-side evidence and did not generally reproduce on the independent set.
See the [registered protocol](BATCH_VOC_PROTOCOL.md).

## Experiment 1 — Equal accuracy, fewer resources

For each method family F and target accuracy a, estimate the minimum resource
needed to reach a. Separately use measured GPU dollars C and mean response time L:

`C_F(a) = min_w Σ_i w_i C_i`, subject to `Σ_i w_i A_i ≥ a`, `w_i ≥ 0`, `Σ_i w_i = 1`.

Replace C with L for the time comparison. Targets are 60%, 70%, 75% and 80%.
Report `100 × (1 − C_VoC / C_baseline)` and its time counterpart. Preserve
negative savings and unreachable targets; the latter are N/A, not extrapolated.

The two panels show required accuracy on the horizontal axis and required
GPU cost or time on the vertical axis. Every real configuration remains visible.
Mixture frontiers describe sample-estimated expected routing among observed
policies; interior points are not independently measured controllers.

## Experiment 2 — Equal resources, greater accuracy

At a GPU-dollar cap c, estimate

`A_F(c) = max_w Σ_i w_i A_i`, subject to `Σ_i w_i C_i ≤ c`, `w_i ≥ 0`, `Σ_i w_i = 1`.

Use the analogous constraint for a mean response-time cap. Report differences
as accuracy percentage points, `100 × (A_VoC − A_baseline)`. The two panels use
the cost/time budget on the horizontal axis and attainable accuracy vertically.

The predeclared direct comparison is BatchVoC(cost price=.1, latency price=.05)
against Fixed512 at batch8. It reports accuracy, GPU-dollar and time differences
together. A lower-cost point with lower accuracy does not establish equal-quality
savings. Matched frontiers against all measured baselines are exploratory and
cannot replace an unfavorable primary comparison.

## Experiment 3 — Money and response time together

Estimate the attainable accuracy surface with both constraints:

`A_F(c,l) = max_w Σ_i w_i A_i`, subject to `Σ_i w_i C_i ≤ c`, `Σ_i w_i L_i ≤ l`,
`w_i ≥ 0`, `Σ_i w_i = 1`.

GPU dollars and mean response-time caps are the two physical axes. The first two
panels show baseline and VoC accuracy contours on a common blue color scale;
the third shows their accuracy difference at the same two caps. Red stars locate
the actual learned policies. Infeasible regions remain blank. Contours come from
measured strategy triples and exact constrained optimization, not an invented
preference function or a required U shape.

The red VoC path and dashed baseline path additionally show the sample-optimal
expected mixtures as both resource caps scale together relative to Fixed512 at
batch8. Accuracy is optimized first, then normalized resource use breaks ties.
These are conditional paths through the empirical surface, not newly measured
controllers; an unconstrained universal optimum is not implied.

## Common controls and genuine measurement density

- Same frozen Qwen3-0.6B revision, float16, sampling and one successful hardware
  profile for all new policies. Baselines share the scheduling improvement.
- 384 controller fitting questions: old320 fitting-only plus64 new training
  questions. Nested validation uses only the new64. The 128-question untouched
  bank excludes all historical cohorts. This is a question-held-out bank from
  the pinned official GSM8K train split, not a standard-test leaderboard result.
- All59 configurations are measured on the same selected64/96/128 questions.
  Size is selected from training-bank timing before any held-out generation.
- The grid contains9 fixed budgets,10 original VoC prices,1 older full-budget
  controller,9 same-head token-only prices,25 joint resource prices and5 fixed
  batch1/4 anchors. The zero/zero joint-price policy is the accuracy-only control.
- The35-policy strong baseline pool includes the accuracy-only control. The
  candidate family contains the other24 resource-aware settings. No dominated
  point is discarded or shifted to make an advantage look larger.
- Checkpoint256, continuation allowances up to1536, final-answer allowance4096;
  no new instruction to give brief answers. The new budget study makes one
  Stop/Continue decision. Earlier four-action evidence stays separately labeled.

GPU dollars are measured allocated batch wall time divided by all queries,
multiplied by a separately verified rate. Response time is each request's actual
completion time after batch admission and is never divided by batch size.
Fresh feature forwards, controller CPU work and service I/O are included.
Pre-admission waiting, model loading, training, idle, disk and network charges
are separate experiment expenses. All policies share a checkpoint barrier;
this serving protocol is part of the claim's scope.

## Uncertainty, fitting and reproducibility

Resample the same eight-question blocks across every configuration,10,000 times.
Retain infeasible draws and report feasibility; do not silently condition them
away to manufacture a95% interval. The single primary contrast is predeclared;
family envelopes, joint surfaces and fitted slices are exploratory.

The joint-resource table uses two named cap pairs: the observed cost and mean
latency of Fixed512/batch8 and of the predeclared primaryVoC. For each of10,000
common-block draws, both caps move together with that same reference policy;
the baseline and VoC joint linear programs are solved on the same draw.
Infeasible draws remain in the reachability denominator and suppress an
unconditional95% interval. These pointwise intervals apply to the named table
comparisons, not the entire dense contour grid or a universal superiority claim.

Supplementary smooth fits use only controlled slices: nine fixed budgets and
five VoC cost prices with latency price held at.05. A bounded quadratic-log model
is checked by leave-configuration-out error against a constant model, with paired
block percentile bands and no extrapolation. Fitted values never determine the
reported advantages. A dense interpolation grid adds no new observations.

This takes the controlled-sweep and empirical-frontier approach of
[Training Compute-Optimal Large Language Models](https://arxiv.org/html/2203.15556v1).
That paper's three estimation approaches fix model size, trace IsoFLOP profiles,
and fit a parametric loss; our three resource comparisons are an adaptation,
not a reproduction of its training scaling experiments or a demonstrated
universal scaling law.

Executed source/model hashes and all causal choices/features must be pushed
before opening the new held-out answers. Raw records stay unchanged. Analysis
exports CSV/JSON and publication-resolution PNG/PDF/SVG. Without a passed real
data audit, new result figures must not be published.

## Publication evidence still needed

The registered GPU experiment is complete; its primary and matched comparisons
do not establish a general VoC advantage. Preserve those findings. A broader
publication claim also needs larger independent official-test and MATH-500
evaluation, faithful appropriate prior-paper controls, and stronger sequential
and training-data ablations. Existing negative results remain in the record;
neither an improved frontier nor publication is guaranteed.

## Ongoing six-action extension

The next USD55-capped round preserves these three experiment definitions and all
previous independent findings. Its [method specification](JOINT_VOC_V2_METHODS.md)
adds Verify/Restart,512 total fitting questions,24 same-batch configurations and
a fresh runtime-sized question-held-out cohort. The original family and stricter
objective-isolation pools are both reported. No new-round result is implied by
the historical59-configuration findings above.
