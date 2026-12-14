# A boundary on the stochastic metareasoning hypothesis

This is a mathematical and synthetic diagnostic. It contains no new LLM
generations, benchmark accuracy, token savings, training-compute measurement,
or evidence from another pretrained model. The frozen online comparison and
the sealed 80-question confirmation cohort remain unchanged.

## Two unbiased Gaussian action estimates do not favor Softmax

Fix two true one-step utilities with gap δ = Q₁ − Q₀ > 0. Let the estimated gap
X = Q̂₁ − Q̂₀ have distribution Normal(δ, σ²). This includes correlated Gaussian
action errors and unequal marginal variances, provided the gap is unbiased.

Greedy selects the better action with probability P(X > 0). Softmax at positive
temperature T selects it with conditional probability sigmoid(X/T). Their
selection-probability difference is

P(X > 0) − E[sigmoid(X/T)]
= ∫₀∞ [f_X(x) − f_X(−x)] / [1 + exp(x/T)] dx.

For x > 0, δ > 0 and σ > 0, the Gaussian density satisfies
f_X(x)/f_X(−x) = exp(2xδ/σ²) > 1. The integrand is therefore positive.
Multiplying by δ proves that every positive finite temperature lowers expected
true utility relative to greedy under these assumptions. At σ = 0 the utility
loss is δ/(1 + exp(δ/T)); at δ = 0 both actions have identical utility.

This is an elementary decision-theoretic boundary, not a novelty claim. It says
neither that all unbiased error distributions have this property nor that all
multi-action stochastic policies are worse. It also does not address a separate
aggregate expected-cost constraint, sequential learning, or exploration.

The important implication is that selected-Q optimism and noisy estimates do
not alone imply a useful positive temperature. Even heteroskedastic *two-action
Gaussian* estimation errors do not establish that implication. Reliability must
characterize relative errors and decision consequences, not merely large
marginal Q variance.

## Prespecified controlled check

The protocol fixes six error structures and six noise scales, retaining every
temperature and control. It analytically averages actions conditional on each
noisy value vector and uses 131,072 noise draws to choose a temperature, then
131,072 separate draws to evaluate it. These are synthetic estimator draws,
not independent questions or model fits. Intervals describe Monte Carlo error
under the specified distribution only.

The scenarios cover unbiased two-action noise, a biased inferior action,
four equal-variance action estimates, an unusually noisy inferior action among
three similar good actions, common additive error, and four-action bias.
Known-mean-bias-corrected greedy and the true-value oracle are diagnostic
controls with information unavailable to the deployed controller.

Sixty folded-density Gaussian quadrature comparisons agree with the sampled
estimates within the prespecified numerical tolerance. A separately implemented
audit adds 360 direct logistic-normal and Gaussian order-statistic comparisons
across the primary and disjoint evaluation panels. The error-correction-minus-sacrifice
identity holds to below 4e-15 across the complete grid. Common additive error
produces zero relative correction, even when selected values are optimistic.

The primary protocol's fit and evaluation RNG seeds are distinct within each
condition, but some seeds recur across different conditions. Each individual
contrast remains separated from its own selection panel; the 36 conditions
must not be treated as independent replications. A separately registered second
evaluation panel uses a namespace disjoint from every fit seed in the grid.
The fitting panel, scenarios, temperature menu and selected recipes are fixed.
Both complete outputs are preserved.

## Same advantage RMSE, opposite uniform-policy effects

A second, explicitly post-inspection construction holds the four true utilities
at `[0, 0.1, 0.1, 0.1]` in both cases. In one estimator, all four action errors
are independent Normal(0, σ²/2). In the other, only the inferior action has
Normal(0, σ²) error. Every nonreference advantage error `e_a - e_0` has the
same marginal variance σ² in both cases. Their correlations differ: 1/2 in
the equal-noise case and 1 in the sole-noisy-inferior case. Marginal action
variances are not matched.

For the sole-noisy-inferior estimator, greedy utility is
`0.1 Φ(0.1/σ)`, while uniform utility is exactly `0.075`. Uniform therefore
improves utility when `0.1/σ < Φ⁻¹(0.75)`. With σ = 0.5λ, this means
`λ > 0.2965204437`. In the equal-noise estimator, the inferior action is
selected less often than 1/4: with all means equal its winning probability
is 1/4, and increasing the other three means strictly reduces that event.
Greedy utility exceeds `0.075`, so uniform sampling is worse.

At λ = 1, the exact uniform-minus-greedy utility changes are **−0.0066971**
and **+0.0170740**, despite identical population advantage RMSE of 0.5.
These are arbitrary utility units, not accuracy points. The example shows
that this particular scalar error summary does not determine the benefit of
randomization; it does not prove that every scalar reliability statistic fails.

The finite-temperature sole-noisy-inferior value is
`0.1 E[sigmoid((0.1 - ε)/T + log(3))]`. Eighty-four independent quadrature
checks validate the new 12-condition grid. Its fit and evaluation seed
namespaces are fully disjoint. The selected finite-temperature curve is
reported on separate noise draws, including small noisy positive-temperature
choices whose independent intervals include zero in the equal-noise case.
This constructed counterexample was specified after inspecting the earlier
synthetic grid; it is not an independent empirical discovery.

Artifacts: `artifacts/stochastic-noise-mechanism-matched-v2` and
`artifacts/stochastic-noise-mechanism-matched-audit-v2`. The audit explicitly
matches the variance matrices' diagonals, checks the exact sign boundary,
and preserves all temperatures. Its figure is separate from real model
accuracy--token frontiers.

## Implications for the ongoing real experiment

1. A positive temperature may be justified by particular relative-error
   structures, not by the presence of prediction noise in general.
2. Improved bias correction or prior regularization can explain a gain without
   a stochasticity benefit. The fresh online comparison therefore retains the
   deterministic mode, direct STOP and same-fit greedy; the independent
   reference analysis also retains a prior-only expected-value control.
3. A temperature selected on finite noisy estimates can be positive even where
   the exact optimum is zero. A fitted temperature curve is not sufficient
   evidence for a predictive scaling law.
4. The synthetic error scale is not training dataset size or training compute.
   It cannot establish T*(D,B,ρ), a break-even workload, or publication readiness.

Reproduction: `python -m stochastic_voc.noise_mechanism`. The additional disjoint
evaluation panel is defined in
`research/stochastic_voc/noise-mechanism-v1/SUPPLEMENT_DISJOINT_EVALUATION.json`.
The complete primary and supplementary JSON grids are retained under
`artifacts/stochastic-noise-mechanism-v1` and
`artifacts/stochastic-noise-mechanism-disjoint-v1` respectively.
