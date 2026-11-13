# Counterfactual Action-Value Learning for Measured Inference Resource Allocation

Working manuscript, updated2026-11-13. Wenhe Ma, Panfeng Jiang, Zhuowei Chen.

The Advantage formulation below and its A64/B64 endpoints remain frozen history. A further Dense Stop experiment adds four-repeat training and35 measured configurations; its independent endpoint is reported separately in Section6. A conditional repair/harm representation update completes both registered recipes and fails its development gates; no independent test is run for those rejected models. A frozen confirmation of the earlier selected joint policy completes64 unused questions and19 fixed configurations; its primary cost failure is retained below. The [earlier manuscript](PAPER_DRAFT_20261110_HISTORY.md) and all historical negative results remain available.

## Abstract

We study whether a small controller can allocate computation more effectively for a frozen reasoning model. Controlled continuations from identical intermediate prefixes supervise correctness gains relative to finalization and action token costs. A separate model estimates physical batch occupancy and response time. We evaluate resources required at matched accuracy, accuracy at matched budgets, and the joint attainable resource–accuracy surface. An initial64-question Advantage cohort shows exploratory gains that fail to reproduce in a separate frozen64-question evaluation. A further four-repeat,35-configuration Dense Stop study on64 unused questions yields an exploratory joint-control point with48/64 correct, matching Fixed512's sample count while using21.08% fewer tokens and20.16% less response time. Its registered primary instead answers two fewer correctly; the exploratory accuracy difference interval is[−7.81,+7.81]pp. At the complete baseline's Fixed512 token cap the new family is0.32pp worse. A further frozen64-question confirmation yields51/64 for the joint0.12 primary versus52/64 for Fixed512, with33.35% more GPU dollars despite15.77% fewer tokens. A prespecified token0.04 secondary answers54/64 with8.49% fewer tokens, but its accuracy interval includes zero and GPU dollars rise6.81%. These measurements expose conditional token savings, weak action ranking and physical batch tails; they do not establish a repeatable equal-quality improvement or a universal scaling law.

## 1. Research question and related work

Our target is all-question answer accuracy under actual inference resources, with a frozen solver. STOP finalizes an answer; it does not remove a difficult question from the denominator. The hypothesis is that action-specific gain learning plus physical batch-cost prediction can improve allocation beyond fixed budgets and confidence stopping.

[Knowing When to Quit](https://arxiv.org/html/2604.18419v5) studies dynamic abstention using an estimated value and an abstention reward governing compute/information tradeoffs. [CoT²-Meta](https://arxiv.org/html/2603.28135v1) already allocates finite inference budgets across expansion, pruning, repair, stopping and fallback. Neither should be described as considering accuracy alone. Our confidence controls are checkpoint adaptations, not faithful reproductions of those complete methods. No numerical superiority over either paper is established.

[Training Compute-Optimal Large Language Models](https://arxiv.org/html/2203.15556v1) motivates controlled sweeps and frontier estimation. Its three approaches vary training tokens for fixed model sizes, trace IsoFLOP profiles and fit a parametric loss. Our three experiments concern inference resources; they do not reproduce its scaling law or imply a universal token–accuracy exponent.

## 2. Intervention and learned quantities

The solver is pinned Qwen3-0.6B in float16. At a checkpoint of at most 256 reasoning tokens, the state contains the question, visible prefix, exact token IDs, remaining budget and declared generation settings. The current Advantage controller chooses among STOP, CONTINUE128, CONTINUE512, CONTINUE1536 and RESTART512 when eligible. STOP closes reasoning and generates a full final answer; all actions share a 4,096-token final-answer allowance. No brevity instruction is introduced.

VERIFY512 remains a measured control, but is not among this round's five trained Advantage actions. This round therefore does not implement the proposal's full verification-capable controller. Earlier verification experiments remain separate evidence.

For an action followed by the fixed finalization procedure, fit

\[
g_a(s)=\mathbb E[Y(a)-Y(\mathrm{STOP})\mid s],\qquad
\tau_a(s)=\mathbb E[T_{\mathrm{action}}(a)\mid s].
\]

Correctness \(Y\) uses the pinned numeric grader. Action tokens include continuation and finalization. Identical saved prefixes and paired seeds give two outcomes per action: noisy supervision, not exact causal values. This is a one-intervention estimand, not the optimal value of arbitrary sequential reasoning.

The previous LoRA encoder and prior probability/token heads stay frozen. Residual heads use causal prefix features and, in selected variants, the 1,024-dimensional frozen representation. Training combines 640 earlier fitting questions and 256 new official-train questions. Four-fold new-question predictions exclude each held-out question from residual-head fitting. The encoder was fitted only on the earlier questions. Physical-resource calibration uses fitting-side contexts; model selection is not a wholly nested estimate of every pipeline component.

Eight head specifications compete on training-side token-budget frontiers. The registered rule selects full_ridge1000 and positive price0.05. Neither A64 nor B64 answers change these weights or this primary price. Three extra CPU development studies test eight gain-weight, five stage-cost and eight nonlinear/ranking variants; all fail their development gates and are not deployed.

## 3. Joint batch allocation

For an eight-request plan \(\mathbf a\), estimate mean correctness gain \(\bar g\), full generated tokens \(\bar T\), allocated batch seconds \(W\) and mean request latency \(L\). Joint action features include tail-sensitive maxima; physical cost is not assumed to equal a sum of isolated request costs.

The implemented scalarization is

\[
U_\lambda(\mathbf a)=\bar g(\mathbf a)-\frac{\lambda}{3}
\left[\frac{\widetilde W(\mathbf a)}{W_{512}}+
\frac{\widetilde L(\mathbf a)}{L_{512}}+
\frac{\bar T(\mathbf a)}{T_{512}}\right].
\]

Time predictions include paid prefix/feature overhead and a controller reserve. Tildes add 0.2 times the gap between an empirical upper estimate and the mean estimate. Denominators are predictions for the common CONTINUE512 reference plan under the same states. This penalty is not a formal tail guarantee. With fixed hardware/rate, allocated seconds are proportional to GPU dollars.

The bounded plan search retains fixed/reference and confidence plans. Available candidates, exact-search status and selected actions are saved before generating their answers. The policy enforces neither a realized-quality floor nor a hard realized-cost guarantee.

## 4. Measurement and controls

All 22 configurations share questions, batch size eight, checkpoint, sampler, solver, L4 service and final-answer allowance. Configuration order rotates over common eight-question blocks. The candidate family comprises eight positive prices. The 14 controls include five fixed budgets, FixedVerify512, three frozen confidence thresholds, three matched-new-head confidence thresholds, the previous RiskVoC and zero-price accuracy-only Advantage.

Fixed512 is a policy on the same solver: up to 512 additional reasoning tokens after the common checkpoint, then finalization. It is neither a separate model nor a prior-paper reproduction. Matched-head confidence controls isolate action allocation from improving the STOP probability model.

| Quantity | Definition |
| --- | --- |
| Tokens | Checkpoint, action and final-answer generation per question |
| GPU dollars | Allocated batch wall seconds divided by admitted requests and multiplied by the verified regional GPU-only rate; includes paid feature, control, tool/bookkeeping work and service waiting |
| Response time | Actual completion time after batch admission, without division by batch size; includes the common checkpoint barrier |
| Experiment expense | Entire VM lifetime, setup, training, idle and shutdown, plus CPU/memory and storage/network reserves; separate from steady-serving GPU comparisons and not an invoice |

A64 uses 64 unused official-test questions. B64 uses the next 64 items of the original registered 192-question bank, with no overlap and identical frozen models/inference helper bytes. B64 is fixed before generation; the decision to replicate follows A64. Report cohorts separately and do not claim adaptive pooled significance.

## 5. Three controlled experiments

A family contains measured points \((A_i,T_i,C_i,L_i)\). Weights \(w\) describe input-independent random routing among entire measured batch policies. These are expected mixtures, not newly executed controllers. Mixing actions within a batch can alter tail cost and is not justified by linear interpolation.

**1. Equal accuracy.** At target \(a\), solve

\[
R_F(a)=\min_{w\ge0,\;\mathbf1^\top w=1}\sum_iw_iR_i,\quad
\sum_iw_iA_i\ge a,\qquad R\in\{T,C,L\}.
\]

Report \(100(1-R_{\mathrm{VoC}}/R_{\mathrm{baseline}})\). The three minima may use different mixtures. Preserve unreachable targets. Matching sample accuracy does not prove equal population accuracy.

**2. Equal resources.** Maximize \(\sum_iw_iA_i\) under one token, dollar or mean-time cap. Report candidate minus complete baseline-envelope accuracy in percentage points. Keep the direct registered primary-versus-Fixed512 contrast separate from exploratory envelopes.

**3. Joint resources and relation.** Maximize accuracy under both dollar and mean-time caps. Display candidate and baseline surfaces on a common scale, plus their signed difference. Separately display all token–accuracy observations, controlled-slice fits and measured-dollar contours.

Dollar contours interpolate only inside the observed token–accuracy convex hull. Similar mean tokens and accuracy can have different physical cost under different action plans. These contours are experiment-specific interpolation, not an identified law \(C(T,A)\). No U shape is imposed. Red paths include whichever measured policies actually attain the empirical optimum, including controls. Dense rendering adds no observations.

Smooth slice fits are descriptive and remain inside measured support. Leave-configuration-out prediction error is compared with a constant model. Fitted values never determine reported gains. One backbone and one serving repeat do not establish a cross-model scaling law.

Uncertainty resamples the same eight-question blocks across all configurations 10,000 times. Infeasible draws remain in the reachability denominator; they are not silently dropped to manufacture a 95% interval.

## 6. Current results

### A64: first independent endpoint

All 1,408 requests and 3,072 new fitting outcomes pass grade, choice and physical-ledger reproduction. All 22 configurations, unfavorable regions and ten figure sets are retained. See [the full report](ADVANTAGE_VOC_RESULTS.md).

| Comparison against all 14 controls | A64 exploratory estimate |
| --- | --- |
| Equal 80% sample accuracy | 17.08% fewer tokens; 17.37% lower GPU dollars; 16.63% lower mean time |
| Fixed512 token cap, 936.78 tokens | 82.69% versus 79.52%, +3.17pp |
| Fixed512 dollar cap, USD0.65947/1,000 | −0.54pp |
| Fixed512 time cap, 24.168 seconds | +3.24pp |
| Broader primary dollar/time caps | +3.29pp |
| Lower Fixed512 dollar/time caps | −0.52pp |

Only 60.93% of paired resamples let both families reach 80%, so an unconditional 95% savings interval is unavailable. Same-token and broader joint differences have intervals [−3.47,+7.97]pp and [−3.13,+7.83]pp. These estimates are not a confirmed population frontier improvement.

The registered primary answers 50/64 versus 47/64: +4.69pp, interval [−6.25,+14.06]pp. It uses 942.75 versus 936.78 tokens and costs USD1.10381 versus USD0.65947/1,000: **67.38% more GPU dollars**, with essentially unchanged mean response time. This negative cost finding remains primary.

Price 0.2 is a retained secondary point: 49/64, 653.30 tokens, USD0.59324/1,000, 17.106 seconds. Against Fixed512 it saves 30.26% tokens, 10.04% GPU dollars and 29.22% time while answering two more correctly. It does not replace the primary or establish these savings against the complete baseline envelope.

### B64: the fixed replication does not reproduce the gain

The [registered replication](ADVANTAGE_REPLICATION_PROTOCOL.md) completes all1,408 requests with identical model/inference helper bytes and no runtime errors. GPU STOP, archive verification and pushed choice sealing precede full import. Independent grades/decisions/resource ledgers pass, as do all ten figure sets and numerical exports. See [the B64 report](ADVANTAGE_REPLICATION_RESULTS.md).

| Comparison against all14 controls | B64 exploratory estimate |
| --- | --- |
| Equal75% sample accuracy | 32.37% more tokens;43.14% more GPU dollars;33.15% more time |
| Equal80% sample accuracy | Neither family reaches the target on this cohort |
| Fixed512 token cap,886.58 tokens | 73.06% versus76.90%,−3.84pp |
| Fixed512 dollar cap,USD0.67932/1,000 | −7.68pp |
| Fixed512 time cap,22.351 seconds | −4.04pp |
| Primary dollar/time caps | 75.00% versus78.03%,−3.03pp |

The same-token and primary-joint intervals are[−7.88,+0.78]pp and[−6.33,+1.56]pp. Only74.91% of resamples make the75% target jointly reachable, so no unconditional95% resource-saving interval is reported. The registered primary ties Fixed512 at48/64, uses9.17% more tokens and45.80% more GPU dollars, and takes9.89% more mean time. Price0.2 saves24.71% tokens/23.72% time but answers five fewer questions; dollar saving is1.90%, with an interval including zero.

The [separate-cohort comparison](../artifacts/advantage-comparison-20261112/three-experiment-comparison.md) preserves all46 target/cap comparisons. Reference caps have each cohort's measured values. No adaptive pooled significance or best-cohort replacement is used. A64's favorable exploratory region is insufficient evidence of a repeatable method advantage.

### Dense Stop: four-repeat labels and35 measured configurations

This separately registered stage reuses896 fitting questions and adds128 official-train questions with four paired repeats per eligible STOP/CONTINUE128/CONTINUE512 action. The answering solver and previous LoRA encoder remain frozen. Two residual heads compete on question-held-out development predictions. Neither passes the engineering gate; the protocol's quality-first fallback locksridge100/token-price0.04 before opening the new64-question official-test answers. Separate32-question resource calibration is rejected because it improves wall-clock prediction but worsens latency. All35 configurations and2,240 test requests complete without runtime errors. [Full audit and tables](DENSE_STOP_RESULTS.md).

The registered primary answers46/64 versus48/64, using14.76% fewer tokens and13.73% less mean response time. It fails the equal-quality objective. Joint-price0.12 is an exploratory grid point with48/64 correct,706.06 tokens and17.91 seconds, versus894.64 tokens and22.43 seconds for Fixed512. It saves21.08% tokens,20.16% mean response time and4.62% GPU dollars. Four corrections and four harms produce the sample tie; the unadjusted paired accuracy interval is[−7.81,+7.81]pp. GPU-dollar savings include zero in their interval. This does not replace the primary or establish population equivalence.

| Complete20-candidate versus15-control frontier | Dense64 exploratory estimate |
| --- | --- |
| Equal75% sample accuracy |17.77% fewer tokens;16.62% less time;4.62% fewer GPU dollars |
| Equal70% sample accuracy |2.11% more tokens;2.71% more time;29.54% more GPU dollars |
| Primary762.62-token cap |+0.86pp,[−5.05,+4.20] |
| Fixed512894.64-token cap |−0.32pp,[−6.25,+3.22] |
| Primary762.62 tokens/19.35-second joint caps |+0.86pp,[−5.05,+4.21] |
| PrimaryUSD0.640/1,000 and19.35-second joint caps |−0.44pp,[−9.07,+4.18] |

Only64.09% of shared-block resamples make75% accuracy reachable for both families, so no unconditional95% savings interval is reported.80% is not reached on the sample by either family. Bounded controlled-slice logit-quadratic fits improve leave-configuration prediction over a constant on this one backbone, but are descriptive and do not enter the comparison metrics. The cost surface's leave-coordinate-out error inside remaining support isUSD0.045/1,000 on28/35 supported coordinates. Its dense drawing grid adds no observations.

![Dense64 measured costs and token–accuracy frontier](../artifacts/dense-stop-20261113/figures/03-measured-cost-support.png)

![Dense64 same-resource results](../artifacts/dense-stop-20261113/figures/02-equal-resources.png)

The joint point reduces mean response20.16%, but full-batch elapsed time only falls from28.44 to27.13 seconds. The gap between batch elapsed and mean completion rises from6.01 to9.22 seconds. Encoder/decision work averages0.264 seconds per batch and remains charged. This is a descriptive clock identity, not a causal padding/scheduling experiment. No batch-size superiority is inferred from these batch8 observations.

The service-agreement check also retains real generation variability:63/64 joint0.12/Fixed512 prefixes match exactly and26 selected actions match. One of those matched-prefix/action/declared-seed requests has discordant correctness. The four favorable and four unfavorable paired results therefore cannot all be causally attributed to action changes. No requests are dropped, no underlying implementation cause is assumed, and these comparisons do not substitute for an independently repeated-policy experiment. [All34 agreement comparisons](../artifacts/dense-stop-20261113/SERVING_AGREEMENT.json).

![Physical batch-clock decomposition](../artifacts/dense-stop-20261113/batch-clocks/05-batch-clock-breakdown.png)

### Conditional repair/harm representation: both completed rounds fail

A new fixed recipe, pushed before the Dense64 test answers were opened, fits
\(g_a=(1-p_0)r_a-p_0h_a\), where\(p_0\) predicts STOP success and\(r_a,h_a\) predict repair conditional on STOP error and harm conditional on STOP correctness under the registered paired-seed coupling. These are predicted from the prefix; no realized STOP answer is supplied at inference. Marginal likelihood is available on all1,024 fitting questions; conditional likelihood uses384 old questions with actual two-repeat paired records and128 with actual four-repeat records. Aggregate-only old rows contribute zero fabricated joint trials.

The independent controller LoRA and output head are updated; the answering solver stays frozen. Four992-question fitting/32-question held-out models and a final1,024-question model complete4epochs. The first three-action round's same-token development advantage is−1.7578125pp, failing the registered+2pp gate. The permitted branch completes768 long-action records on the same128 saved prefixes (512 uniform and256 mixed-context requests), retaining720 before a fixed collection timeout and completing only48 missing records in a protected recovery. The identical four-action refit also fails:−1.7633pp at the reference token cap. Its selected point reaches79.10% training-MC accuracy versus78.71% but needs27.00% more tokens. The two fixed STOP-anchor probes fail, as does a separately registered equal-quality token-saving qualification (37.29% more tokens versus its stronger complete control envelope). All10 trained models, full2560-record bank and negative settings are preserved and audited. This is a larger action menu, not more independent questions. No independent serving test is run for the rejected models. [Complete results](PAIRED_REPAIR_LONG_RESULTS.md).

### Frozen Dense confirmation: the selected primary does not repeat its efficiency gain

All64 fresh official-test questions ×19 fixed configurations complete, with1,216 requests and zero runtime errors. Model/choice commit1d24c86474bb75fc9e1205036331d064cd63e4a0 is pushed before full outcome import. The same solver, encoder, gain/length head and physical-cost model are reused; there is no new fitting or calibration. All15 controls and four candidates remain. [Full report and eight figure sets](FROZEN_DENSE_CONFIRMATION_RESULTS.md).

The prespecified joint0.12 primary answers51/64 versus52/64. It saves15.77% full generated tokens and15.70% mean response time, but costs33.35% more GPU dollars. Its paired accuracy interval is[-9.38,+6.25]pp; all three resource-saving intervals also include zero. Token0.04 is a prespecified secondary:54/64 versus52/64,8.49% fewer tokens and7.66% less mean response, but6.81% more GPU dollars. Its unadjusted accuracy interval is[-4.69,+9.38]pp. It does not replace the failed primary.

| Complete4-candidate vs15-control sample frontier | Frozen-confirmation estimate |
| --- | --- |
| Equal80% accuracy |18.43% more tokens;20.75% more time;9.95% more GPU dollars |
| Fixed512926.45-token cap |+0.54pp, interval[-9.38,+3.13] |
| Fixed51223.33-second cap |+0.50pp, interval[-9.38,+3.13] |
| Fixed512GPU-dollar cap |−4.56pp; only58.47% of resamples jointly feasible |
| Fixed512token/time caps |+0.54pp, interval[-9.38,+3.13] |
| Fixed512dollar/time caps |−4.56pp; infeasible resamples retained |

At80% accuracy, only85.13% of paired resamples jointly reach the target; no unconditional savings interval is reported. Blue joint-resource contours are exact expected-mixture optima with both caps enforced. The token–accuracy cost plane is a separate, experiment-specific interpolation. Neither drawing adds observations.

The primary's batch elapsed time is41.74 seconds versus31.30 for Fixed512, while mean response is19.67 versus23.33. Two retained batches take101.89 and99.60 seconds, with slowest requests generating4,480 and4,366 full tokens and answering incorrectly. Its batch-clock point forecast underestimates mean elapsed time41.08%. All slow outputs remain charged. These are descriptive traces, not an action/scheduler ablation or a causal separation of serving randomness.

A fixed-budget curve trained on the earlier cohort is frozen after generation starts but before target unblinding. It predicts7/9 supported new settings with7.60pp RMSE versus9.30pp for an old constant, without new-cohort calibration or extrapolation. This provides a limited cross-cohort prediction check; the error remains large, only one backbone is studied, and nine configurations share questions.

## 7. What the batch8 diagnosis says

The all-reference fallback problem is absent in A64: neither the primary nor price 0.2 selects CONTINUE512 for all eight requests in any test block. This fixes inactivity, not efficiency. The primary's cost increase comes mostly from action execution and mixed-action tails; feature/controller overhead is small. Saving tokens does not imply proportional dollar savings.

The 13 later CPU candidates fail their training-side gates. The best learned stage-fraction variant lowers held-out batch-wall prediction RMSE by only 0.10%, below the 5% gate. Fitting these models supplies no new serving-efficiency result.

A further [training-only diagnostic](ADVANTAGE_TRAINING_DIAGNOSIS.md) finds 60.53% correct ordering among unequal observed-outcome action pairs. Picking the best action on the same two repeats gives an optimistic 88.09% score, but selecting with one repeat and scoring the other gives 74.41%, below Fixed512's 79.10% training MC accuracy. These paid-outcome selectors are not deployable policies. They expose label noise and weak conditional ranking rather than a guaranteed 88% opportunity.

A [fixed eight-setting nonlinear/ranking development study](NONLINEAR_GAIN_DEVELOPMENT_RESULTS.md), registered before B64 outcomes, also fails its engineering gates. All40 CPU-fitted fold/final heads are retained, with49,152 serialized predictions reproduced exactly. The best same-token difference is−0.78pp against its complete fitting-side control envelope. Further correction/harm, mean-gain and nested shrinkage experiments bring the CPU development count to32 fixed settings, all failing their respective gates. Correction/harm modeling improves gain MSE2.8% and unequal-outcome ranking60.53% to62.65%, but a mean-only diagnostic ranks68.67%; these improvements do not translate into a qualifying policy. [Nested shrinkage](SHRUNK_GAIN_DEVELOPMENT_RESULTS.md) yields−1.13pp/−0.13pp same-token contrasts, with most final reliability weights near zero. No setting is deployed or counted as a new held-out efficiency result.

## 8. Evidence still needed

One later [STOP-relative LoRA update](STOP_GAIN_LORA_RESULTS.md) directly retrains the representation on640 old plus256 new fitting questions. Four question-held-out folds and a final896-question model complete4epochs each. It also fails its development gate: ranking falls to57.35%, and accuracy at Fixed512's token cap is3.00pp below the complete312-point development frontier. The final model ranks93.63% on those same256 seen fitting questions; this descriptive gap is not an independent accuracy result or proof of a single failure cause. All five adapters,27,648 independently reproduced prediction scalars and all nine price points remain available. The candidate is not deployed and the answering model remains frozen.

The current deliverable includes separate failed frozen replications, some secondary token/time improvements, and concrete gain-generalization and physical-tail failure modes. A stronger paper needs repeatable independent frontier improvement, calibrated full-output batch tails, faithful budget-matched published-method controls, more official-test questions, MATH-500, question-only/multiple-prefix controls and another backbone. The full four-interval study closes cumulative conservative planning atUSD79.53672 underUSD80, with the GPU stopped. All10 newly trained repair models remain rejected. The next measured-throughput plan estimates8.24L4hours/$9.57 for a256-new-question prototype plus64×19 confirmation, or21.18hours/$23.80 for512×19; neither new budget nor new allocation is activated. These figures are planning estimates, not invoices or performance guarantees. [Next compute](NEXT_OPTIMIZATION_COMPUTE.md).

[Reproduction](ADVANTAGE_VOC_REPRODUCTION.md) · [source-chain progress](ADVANTAGE_VOC_PROGRESS.md) · [training locations](TRAINING_HISTORY.md) · [baseline status](BASELINE_COMPARISON_STATUS.md) · [earlier manuscript](PAPER_DRAFT_20261110_HISTORY.md).
