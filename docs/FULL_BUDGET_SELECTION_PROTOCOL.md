# Secondary full-budget validation after pilotA

Registered2026-11-09 after pilotA was audited, whileB's150-question test was
running and before anyB or conditionalC answer/correctness was inspected.
PilotA informs this method change; it is not an independent test of the new
method. The originalB/C models, sampling, endpoints, source bundles and
cumulativeUSD30 guard remain unchanged.

## Specific hypothesis

PilotA's prespecifiedλ.1 controller chose1536 on all20 questions. Its128 and1536
token-increment mean absolute errors were319 and449 tokens. B's original CV
selects at cap512 using only0/512 even though deployment allows four budgets.
We will test whether selecting on the complete deployment action set improves
budget allocation. This is one planned method refinement, not a search overB/C
results or a replacement of the original primary endpoint.

## Training-only procedure

Reuse exactly old200 + newB train100 + pilotA train20 =320 official training
questions and the same paired labels, feature families, ridge10/100/1000,
risk0/.1/.25, empirical success widths, shared heads, prices and tie rules.
In five question folds, hold out only the120 questions with all-budget labels;
the old200 remain in each fold's fit set. No missing128/1536 outcome is imputed.
Each new question supplies out-of-fold predictions once, with all legal budgets
0/128/512/1536. Select at cap1536 and price.1 by paired utility versusFixed512
minus one empiricalSE, with the original tie rules. These are selection-CV
scores, not an unbiased nested-CV performance claim. Final heads refit all320.

Train a matched-data budget-blind model with the identical full-budget selection
procedure. Its nonzero-budget values remain equal within a state. Fit the matched
confidence threshold from the selected aware model's out-of-foldSTOP head,
using cap1536 and the original threshold grid. No changes to the frozenLLM,
prompt, final answers, grading or any generated action branch are permitted.
PilotA outcomes are never fitting targets; B/C outcomes are neither read nor
used for design, selection or fitting.

## Sealed secondary replay and accounting

Freeze the two new models and source beforeB/C outcome inspection. For each
saved causal prefix, compute52 secondary choices:24FullBudgetVoC,24FullBudgetBlind
and4FullBudgetConfidence. All prices share each model's heads. Only prefix tokens,
remaining allowance and available budgets enter choices. Never open rollout or
answer files while producing these choices. Profile dispatch on the existing
VM using the same numerical helpers, in a separate CPU process; it issues no
LLM generation and changes no original state/model/outcome file. Prefixes may
already have generated branches, so this is explicitly **pre-unblinding offline
policy replay**, not another online intervention trial. CPU dispatch scope and
source/model/state hashes are retained. New choice files are pushed before any
B/C outcome extraction or inspection. If profiling is incomplete, do not silently
replace hardware timing with localCPU timing or omit affected questions.

The original fully observed action table provides each new policy's selected
correctness and complete inference cost without paying for new generation.
Charge the shared prefix once, the selected continuation and full answer, and
retain same-VM dispatch timing separately. Compare the prespecified secondary
FullBudgetVoCcap1536λ.1 with originalBVoCλ.1, Fixed512, Fixed1536, the matched
FullBudgetBlindλ.1 and FullBudgetConfidence. Report all108 original+secondary
policies and paired20k question-bootstrap pointwise intervals. Preserve the
original150 primary, any50 supplement, and pooled200 supplementary separately.
No new secondary contrast becomes the original primary; no post-result price
selection or universal model-superiority claim is allowed.

Primary figures remain unchanged in scope. A separate secondary figure focuses
on all full-cap prices of the newVoC, matched new blind/confidence controls,
originalBVoC and the four fixed-rule mixtures. JSON/CSV retain all caps, families
and negative/dominated/coincident points. The same evaluation weight.1 applies
to every total-loss point; no fittedU or synthetic observations.

This refinement uses localCPU training and CPU dispatch on the already running
privateT4 VM. It adds no generated branches or GPU instance. All existing
allocation and automatic shutdown guards remain active. Further changes based
onB/C scores require fresh confirmation data and another explicit protocol.
