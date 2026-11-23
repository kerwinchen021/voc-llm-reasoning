# P4: reliability-aware action selection

Current conclusion: no independently supported efficiency improvement. The original online primary policy improves the accuracy point estimate by 1.39 pp but uses 2.03% more output tokens; its accuracy interval crosses zero. Independent counterfactual reference sampling finds selected-value optimism, but the primary sampler's relative error correction is smaller than its predicted-value sacrifice.

Follow-up development retains the original Q architecture. Nested calibration v4 gives 75.4163% accuracy and 748.3631 full tokens versus original greedy at 75.3906% and 612.2422. Frozen-Q calibration/cost selection v5 gives 75.0000% and 583.7617 tokens: 4.6518% saving with a 0.3906 pp accuracy loss. All three wrapper seeds choose the same deterministic v5 rule. Neither clears the advancement gate.

The finite-head minimax-regret probe also produces no accuracy-qualified training-side candidate across 24 settings. Its registered selection falls back to original greedy. Details and all nontrivial negative results are preserved in `P4_REGRET_PROBE.md`.

The error-source diagnosis reconstructs 726 non-STOP/STOP contrasts. At the original utility weight, cost error is much smaller than utility error, but four-draw reference noise remains material. This motivates studying value reliability and reference precision; it does not establish that a particular adaptive sampler works. See `P4_ERROR_BUDGET_DIAGNOSIS.md` for algebra, cross terms and conditional intervals.

The running v6 study adds actual budgets, deterministic modes, matched-entropy controls, bootstrap Thompson and training-only head-disagreement scaling. Benefit must survive strong controls and fresh follow-up; the single-decision executor cannot identify sequential exploration. Source and diagnostic artifacts remain separately versioned rather than replacing prior negative evidence.
