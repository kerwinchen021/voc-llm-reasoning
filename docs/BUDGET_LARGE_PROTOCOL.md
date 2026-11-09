# Expanded actual-budget study under the revised USD30 total

2026-11-09. While pilotA was collecting training labels and before any pilotA
held-out outcome was inspected, the user explicitly addedUSD10. The cumulative
limit is nowUSD30, not a freshUSD30. PilotA keeps its original protocol andUSD20
runtime guard. This registered studyB adds data and validation; it does not
replace pilotA, the old50-question endpoint or the previous failedCrossfit gate.

## Data and frozen learning

Freeze100 fresh officialGSM8K train questions, excluding all old cohorts,
the200 old training items and pilotA's20 items. Freeze a new200-question official
test bank excluding every prior cohort, including the entire original200 test
bank. Selection uses deterministic question hashes, not model outcomes.

Use the same0/128/512/1536 extra-reasoning allowances after a256-token exact
prefix,4096-token complete final answers, paired two repeats, frozenQwen3-0.6B
FP16/vLLM and sampling/grading as pilotA. Training batches, held-out generations
run solo with no prefix caching. No synthetic concept curves or forced U-shape.

Fit the same shared marginal-value controller on old200 + pilotA train20 + new
train100 =320 unique training questions. Retain pilotA's feature families,
ridge10/100/1000, heuristic risk0/.1/.25, cap512/price.1 training-CV selection,
confidence grid and tie rules. No retuning after seeing pilotA test scores.
Preserve source snapshots so pilotA's exact trainer can be refitted separately.

Add a matched-data budget-blind ablation: remove budget inputs/interactions,
retain state inputs and all identical paired labels, and independently select
from the same CV grid. Its nonzero-budget predictions are identical within a
state; it can chooseStop or the largest allowed continuation. It is an ablation,
not a claim that all other published methods ignore cost. Main model and ablation
are frozen together. Independent selection uses only training groups.

## Test-size rule and reporting

Read ONLY pilotA's completed comparison manifest counts and elapsed time, not
answers/correctness. Set planning seconds/question =1.25*A solo wall_s/questions+10.
IfA did not complete, use375 seconds/question conservatively. After the new
training/fitting phases, choose largest200,150,100,50 with
`n * planning_seconds_per_question +900 <= guarded_remaining_seconds`.
The chosen prefix of the new frozen test bank and all model/config hashes are
saved before anyB test prefix/outcome. If none fits, preserve training and stop.

Report56 frozen points: four fixed budget policies, four confidence caps, six
prices at four caps forVoC, and six prices at four caps forBudgetBlind.
Primary is VoC cap1536 price.1 paired utility versus fixed512; fixed1536,
matched-dataBudgetBlind and confidence are additional references. Show all four
within-policy budget response points, full-cap price sweeps, cost/accuracy and
solo-latency frontiers, matched-budget gaps against all fixed mixtures, and the
fixed evaluation-price.1 total loss. Every repeat is averaged within question;
paired20k question-bootstrap intervals are pointwise, not simultaneous.
No pooling pilotA/B as if a new preregistered endpoint. All negative points,
coincidences and infeasible mixture draws remain visible/reported. Lowest sample
means do not establish stableU-shapes, optimum budgets or universal superiority.

## Revised cumulative guard

ReserveUSD10 for earlier rounds andUSD3 for network/storage. At the unchanged
conservativeUSD1/hour allocatedT4 envelope, the cumulative current-round ceiling
is61200seconds (17hours):10+3+17=30. This adds9GPUhours andUSD1 reserve to the
old allowance. Before start, recompute all earlier allocated time from pilotA's
actual start/stop records and its prior ledger21737seconds. Reject any intervening
unaccounted run. Safety120seconds, guest600seconds and phase300seconds reserves
remain; only one privateT4Spot is allowed. Every failed, startup, idle and copy
minute counts. No budget reset; these are planning guards, not a live invoice.

New100-question acquisition is limited to7200seconds, fitting each model600seconds,
and evaluation to guarded remaining time. If any phase fails, preserve partials
and stop. Copy results then stopVM/delete temporaryNAT/router; close exportHTTP.
Models and plans are pushed before outcome inspection. PilotA outcomes remain
uninspected while designingB; do not use them for model or test-bank selection.
Export raw artifacts, official-gold audit, saved-choice reproduction, CPU refits,
completeCSV/JSON, restrained publication-stylePNG/PDF/SVG, Chinese progress and
README to thepanfeng-jiang branch. Strong trade-off visibility must come from
measured cost/accuracy changes, not chart manipulation or extra computation
beyond the revised cumulative limit.
