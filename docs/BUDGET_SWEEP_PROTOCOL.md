# Budget-aware VoC and a paired multi-budget follow-up

2026-11-09. This protocol is pushed before new labels. The user now explicitly
requests improvingVoC and actual multiple-budget measurements, with the SAME
project-total USD20 ceiling. This is a new focused follow-up, not a rerun or
reinterpretation of the failed Crossfit gate. All original endpoints and failures
remain in their archives. No U-shape or model superiority is promised.

## Controlled intervention and scope

FrozenQwen3-0.6B revisionc1899de289a04d12100db370d81485cdf75e47ca, FP16,
the cachedvLLM0.11.2 environment, sampling.6/.95/topk20 andnumeric_v2 remain.
One exact256-token checkpoint per question is shared by continuation allowances
0,128,512,1536. Final-answer allowance stays4096, with the original complete-solution
prompt. Total remaining allowance5632 is constant across conditions; candidate
extra reasoning allowance is a separate causal controller input. Each budget has
two actual same-seed interventions. No truncation of a longer rollout substitutes
for independently executing its shorter budget. Naturally finished thinking
has onlySTOP available; all larger caps then select that same measuredSTOP.

This focused component choosesSTOP/CONTINUE with an allocation of additional
tokens. It does not claim progress onVERIFY/RESTART or the full proposal.
Training forks may batch; held-out prefixes and all held-out generations are
single-request, with prefix caching disabled. Budget order rotates by question
index. Prefix cost is charged once to every deployed policy; action, full final
answer, input tokens and measured controller time are retained. Batched training
elapsed time is never used as a deployment latency measurement.

## Learning improvement and frozen selection

Use the existing200 official training questions and their pairedSTOP/512 labels.
Acquire20 fresh official-train questions, excluding all previous cohorts and
training questions, at all four budgets with two repetitions. The new controller
learns paired correctness/cost differences relative toSTOP, sharing state slopes
and budget inputs/interactions. Each question has equal total regression weight.
The continuation-budget input enables allocation across measured compute levels;
the old fixed512 model did not learn such a response.

Fit causal counts/text encoders inside question-grouped five-fold training CV.
Grid: ridge10,100,1000; counts/text; empirical risk multiplier0,.1,.25.
Select mean paired utility improvement versus fixed512 minus one empiricalSE,
at price.1 and cap512. Selection compares onlySTOP/512 for every question,
so old/new items do not have different candidate actions during selection.
Ties prefer fewer measured tokens, greater risk, stronger ridge, then counts.
Success residual90th quantiles are heuristic score penalties, not calibratedQ
intervals. These selection-CV scores are not independent confirmation or a new
nested-CV claim. A matched confidence baseline fitsSTOP correctness with the same
encoder; its threshold0,.5,.65,.75,.85,.95,1.1 uses the same training-CV criterion.
Refit selected heads on all220 training questions. Shared heads serve all prices.

## Held-out pilot and endpoints

Use the first20 or12 of the still-unused final50 test-bank questions, in the
already sealed bank order, selected BEFORE any new test outcome. Size depends
only on remaining guarded time and measured training generated-token volume:
per-question seconds=1.25*(training total generated tokens/question+256)/26+10.
Choose largest20,12 with n*seconds+600 <=remaining guarded seconds. If none fit,
save training/models, stop and report no independent test.

Freeze controller, grids, data/config hashes and question membership before
held-out generation. Every policy chooses before any outcome for that question.
Policies: four fixed budget caps; four confidence caps; sixVoC prices
0,.05,.1,.2,.4,.8 at each of the four caps (32points including coincidences).
Primary: BudgetVoC cap1536 price.1 paired utility versus fixed512, with fixed1536
as another deployment reference. Also report all four actual budget-response
points, all six full-cap price points, accuracy/token/solo-latency frontiers,
matched-budget gaps versus all fixed-budget mixtures, and total loss at the same
fixed evaluation price.1. Repeats are averaged within question; paired20k
question bootstrap seed42 gives pointwise, not simultaneous, uncertainty.
Preserve infeasible mixture cases and all negative/dominated points. No changing
prices, cohorts or weights to obtain a visually clearU. No comparing the new
pilot's accuracy level to the old50/150 as evidence of a method gain.

## Same cumulative spending guard and preservation

At preparation,21737 rounded allocatedGPU seconds are already used in the
current round. USD10 earlier-round reserve and USD2 network/storage reserve stay
fixed. With the original28800-second ceiling and120-second safety buffer,
at most6943 cloud seconds remain. Fresh GCP timestamps must reproduce this
ledger before starting one privateT4Spot; any intervening run is a hard failure.
Guest shutdown is600seconds earlier; phases reserve an additional300seconds.
Startup, idle, copying and failed time all count. This is a conservative planning
guard, not an invoice. Retained disks still accrue storage expense.

Training acquisition is capped at1800seconds and controller fitting300seconds;
runtime protection takes priority over sample completion. Preserve partials,
never silently replace a failed question. Archive raw outputs, code/config/model
hashes, official-gold audit, saved choices and refit checks. Keep new test outcomes
uninspected until model/plan seals are pushed. StopVM, remove temporaryNAT/router,
close export services, then publish actual results and restrained vector figures
to thepanfeng-jiang branch. No synthetic concept curves in experiment figures.
