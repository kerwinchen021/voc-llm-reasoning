# ext-baselines-B — generation-heavy training-free baselines (design draft, 2026-11-24 13:35; GPU time needs user approval)

Same setting as ext-baselines-A (Qwen3-0.6B fp16, RTX 5090, dev cohorts 477 + 623, 4 seeds, Original70 reference,
generated-token billing incl. judge/probe tokens, selection/hold-out split by sha256 % 5).

## BOSS (arXiv 2610.26383) — adapted
- Author policy: GENERATE candidates / JUDGE pairs under one shared budget B.
- Known interface problem (P42 check): with the author's free-text judge prompt and 4-token cap, 0.6B gave 0/16 exact A/B.
- Declared adaptation: the judge prompt is the author's, but the verdict is read as P("A") vs P("B") from one forward pass
  (constrained choice, 1 billed token). Candidates = native thinking (budget 512) + answer, as in ext-A.
- Budgets B ∈ {1×, 2×, 3×} Original70 mean cost; report all, pick by the ext-A selection rule.

## CoT2-Meta (arXiv 2603.28135) — "lite" re-implementation (no author code)
- Modes Direct / Decompose / Verify, UCB (β = 1.25) over partial chains, ≤ 16 calls, generator T = 0.4, top-p 0.95.
- Oracle reward r = 0.2·Sem + 0.5·Log + 0.3·Fix and value v = 0.4·v_out + 0.6·v_proc are scored by the same 0.6B model
  with our own prompts, read as Yes/No probabilities (declared). Prune < 0.35, repair r < 0.5, stop ≥ 0.90.
- Expected to be far above Original70 cost; reported on the cost axis as-is.

## Order of work
1. Prompts + structural test with a fake backend (CPU).
2. 8-question interface smoke (GPU, minutes) to check verdict validity and token ledgers.
3. Full run only after the user approves its GPU time (estimate after the smoke).
