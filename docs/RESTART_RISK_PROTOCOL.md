# Restart-risk follow-up: fixed prospective USD4 study

The user explicitly authorized a newUSD4 increment after StageA's closed
USD57.354530 conservative account. The new ceiling is the carried amount plus4
(USD61.354530), not a fresh project budget. This does not authorize the older
proposedUSD15 extension. One temporary L4, maximum10680 provider seconds and a
600-second earlier guest deadline, plus120-second STOP cushion and oneUSD0.60
storage/network reserve, keep the worst normal increment atUSD3.90 under the
USD1.10/hour guard. Failed capacity requests reduce the remaining allowance.
Original stopped VMs/disks are preserved. No new NAT or public IP is needed.

## Fixed training and policy changes

Reuse only the640 existing fitting questions (old512 plus StageA training128),
including their paired uniform outcomes and320 physical training contexts.
StageA's32 evaluation outcomes may diagnose the previous failure but are not
fitting, calibration or primary-selection inputs. No future64-question labels
are opened before the pushed model/choice seal.

Train four held-new-question q/v LoRA models and one final model, four epochs,
rank8/alpha16, seeds242..245/final242; the answering Qwen3-0.6B remains frozen.
Loss: BCE +0.1 cost Huber +0.25 reference-gain MSE +0.2 paired utility ranking,
with prices0/.025/.05/.1/.2/.4/.8. The optional shared trainer price argument
preserves its previous defaults. Full solver prompts,256 checkpoint,5632
remaining allowance and4096 final-answer cap are unchanged.

Calibrate six action-specific success-logit biases with ridge2 using training
OOF predictions. Four grouped folds produce the calibrated values used for
training-side policy selection; final biases use all128 new fitting questions.
The physical19-feature paired mean model is refit. Per-action90th-percentile
multiplicative/additive token residuals use full uniform rollouts, and grouped
physical error produces an additional empirical upper-cost margin. These
statistics are trained risk estimates, not a universal coverage guarantee;
upstream representation/resource folds are not nested as a complete pipeline.

The old hard requirement “predicted quality at least reference AND both resources
below reference” often admitted no plan after controller overhead. This study
instead measures an explicit soft-utility Pareto family: predicted success minus
price times the average normalized GPU-wall and latency cost, with a.35 penalty
on the empirical upper-minus-mean tail. The reference is always a candidate.
This is a changed formulation, not a claimed enforcement of the old hard caps.
Reference selections and their fractions are logged even though the new search
has no hard-constraint fallback, preventing a relabeling of identical behavior
as success. Real matched-resource improvements are determined by measurement.

## Sixteen same-question configurations

Five fixed budgets0/128/512/1024/1536, Fixed Verify512, prior learned LoRA under
shared batched features, confidence stopping at calibrated STOP probability.8,
seven new prices0/.025/.05/.1/.2/.4/.8 and a no-tail-risk ablation using the selected
primary's price. The zero-price accuracy-only variant and no-tail ablation are
controls. Six positive-price strategies form the joint-resource candidate group;
all ten other configurations remain in its baseline envelope. The confidence
policy is a simple control, not a reproduction of Knowing When to Quit.

Before any fresh generation, select the primary among the six positive prices
whose training-OOF MC success meets the reference: minimum normalized predicted
mean wall+latency; if none meet it, maximum MC success first. Tie by lower price.
Training action replay supplies no newly measured mixed-plan savings. The chosen
model, resource calibration and PRIMARY_LOCK are frozen before timing/evaluation.
Every registered price is measured regardless of the primary selection.

Timing8 uses fitting questions and all16 strategies. Only start the complete64
fresh questions if1.25*timing_wall*8+300 fits inside remaining guest time with
another300-second buffer. Otherwise preserve training/calibration and stop.
All64 questions exclude every previous fit/cohort/historical ID. One serving
repeat, shared batch8 scheduler, counterbalanced order, exact-prefix one-batch
encoder forwards for both old/new controllers, same grading and full paid work.
Unsuccessful answers, checkpoint mismatches and infeasible resamples are retained.

The three experiments remain matched accuracy; matched dollars or response time;
and both resources jointly. Use actual measurements and paired common-block
uncertainty, with expected-policy-mixture contours clearly labeled. Additional
curve fits are descriptive and never determine reported improvements. No imposed
U shape, test-selected hyperparameters, cross-cohort pooling or external-paper
superiority claim is permitted. Preserve/push models, raw outcomes, audits,
plots/tables and README, then delete only the new temporary VM/disk/image.
