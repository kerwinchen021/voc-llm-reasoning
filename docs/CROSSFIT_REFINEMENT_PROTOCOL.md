# Crossfit refinement after the first negative study

2026-11-09, America/New_York. User requested clearer trade-offs and continued
method improvement. This plan is registered before generating further labels
or reading any of the remaining 50 bank outcomes. The old 150 questions are
already unblinded development evidence and cannot become a new blind test.

## Hypothesis and fixed training procedure

The original λ=.1 controller selected Restart on120/150 test states. It used
one30-question calibration partition and independently selected hyperparameters
for each price. Test ranking was weak. The hypothesis here is that a fixed
Continue fallback, nested question-level cross-validation and a shared head
configuration across prices can reduce unstable allocation.

Use the existing frozen solver/inference/grader protocol unchanged: Qwen3-0.6B
revision c1899de289a04d12100db370d81485cdf75e47ca, FP16/vLLM, checkpoint256,
action512, final4096, remaining4608, numeric_v2, paired seed42. No base-model
fine-tuning or short-answer instruction. Only the small CPU controller changes.

The original100 fit/calibration questions become a development training pool
for the new procedure, clearly changing the old70/30 split. New labels may add
100 different official-train questions, four repeats per eligible action,
excluding all existing training cohort questions. Both sources stay separate
and retain their original bytes. Original-split GainCost/Confidence/Legacy
controls use exactly the same total sources for a matched-data comparison.

For Crossfit, use five outer question folds. For each outer training subset,
four inner folds select a configuration. The final configuration uses five
inner folds on the full training pool. Vocabulary and normalization are fit
inside each fitting fold only. Final deployment heads refit the full pool;
outer test folds are excluded from all their selection and calibration steps.

Candidates: feature family counts/text; ridge alpha .1,1,10,100,1000; fixed
success-discrepancy multiplier0,.1,.25,.5,1. For each candidate, OOF predicted
correctness contrasts relative to Continue produce absolute residuals. Their
90th higher sample quantile is a heuristic per-action penalty, independent of
the token price; Continue has penalty zero. It is not a formal Q interval.

Select configurations by primary λ=.1 OOF paired utility improvement over
Continue minus one empirical standard error. Ties prefer lower observed tokens,
then greater penalty, stronger regularization and counts features. This is an
engineering selection criterion, not a population confidence guarantee.

The six deployment prices remain0,.05,.1,.2,.4,.8. All six artifacts share
identical encoder, heads, success penalties and multiplier; only price/name
change. The primary point stays.1. This makes predicted action cost monotone
with price, up to numerical ties; realized cost need not be monotone. Verify
availability and cost accounting remain unchanged.

## Engineering gate before an independent pilot

Evaluate the complete nested procedure on its outer folds. Use full generated
tokens, charging the checkpoint once. This is training-side CV, not test
performance. A new pilot is allowed only if the outer λ=.1 point jointly has:

1. At least10% mean token saving relative to Continue.
2. At most2 percentage points lower mean accuracy.
3. Nonnegative mean paired utility improvement at price.1.
4. Positive matched-budget accuracy gap above the four fixed-rule mixture
   frontier on these CV rows; an infeasible reference does not pass.

These thresholds are an experimental spending gate, not a significance test.
If the gate fails, preserve the negative result and remaining test bank;
do not keep changing this grid until a test can be launched.

If it passes, freeze all models and use only the last50 questions of the
original200-question bank in the already sealed shuffle42 order. Select the
largest pilot size in50,30 fitting the remaining guarded time before any new
test outcome is generated. Use measured old test runtime88.40125 seconds per
question times1.25, plus300 seconds of phase reserve. Keep the original primary
50 and supplementary150 analyses unchanged. This new pilot is separately
labeled follow-up development evidence, not a replacement endpoint or a
publication-level confirmation. All original actions have two test repeats.

## Same cumulative USD20 allowance

Before any resource start, verify both old VMs stopped and temporary routers
absent, and recompute prior allocation from the previous actual start/stop
records. At registration it is18391 rounded GPU seconds. The round's existing
28800-second cumulative ceiling and USD10 prior-round/USD2 network-storage
reserves are unchanged. Cloud maximum after120-second safety reserve is10289
seconds; guest/phase guards stop earlier. Do not reset elapsed time or treat
credits as free compute.

The new100-question acquisition is the first paid stage. If fitting, pilot
gate or remaining time fails, stop after saving the training/model results.
There is no new USD14 authorization. The larger300-test plan from the previous
report is a separate future estimate, not this bounded refinement run.

Code, data membership and this protocol are pushed before new sampling. Final
model hashes, pilot membership and sizes are saved before any new test outcomes.
On exit, copy outputs, stop GPU, delete temporary NAT/router and close export
services. Preserve every failed/partial run and charge its allocated time.
