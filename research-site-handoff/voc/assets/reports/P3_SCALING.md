# P3: training scale, actual budget and stochasticity

Current state, 2026-11-18: the actual five-budget study is running. No v6 performance results have been analyzed. It preserves the frozen Qwen3-0.6B, ten features, five linear Q heads, original utility and four action executors.

Completed one-budget development evidence does not support a predictive scaling law. On the expanded cohort, the rule tested on six excluded training-size/fit configurations has mean utility regret 0.004563, versus 0.003193 for always-greedy and 0.004315 for a fitting-grid constant. All configurations share the 64 development questions. This is excluded-configuration prediction, not independent-question confirmation.

The registered next matrix is B=640/1000/2000/4000/4608, D=24/48/96 questions and fit seeds 42/43/44. Each actual budget regenerates prefixes and two paired continuations per feasible action on 96 training and 32 reused-development questions. Answer caps are B−512. Budgets 1000/4000 are excluded from fitting a recommendation rule. Their recommended temperature must be sealed before their policy grids are evaluated. A reliability-aware nearest-neighbor rule is compared with a size/budget-only rule, a fixed fitting-grid temperature and always-greedy.

Acquisition is governed by `research/stochastic_voc/budget-study-v6/PROTOCOL.json` and immutable registration r3. The corrected local audit entrypoint is `stochastic_voc.audit_budget_r3`; its two-line compatibility diff is documented separately. No acquisition, outcome or selection rule changes accompanied that audit correction.

The bounded job's local completion pipeline is `stochastic_voc.budget_finalize`. It requires complete hash-verified acquisition, runs audits and fits, and produces all-policy tables and three figures. The existing-data plotting preflight is explicitly marked as software-only and is not v6 evidence. The 80-question confirmation cohort remains sealed.
