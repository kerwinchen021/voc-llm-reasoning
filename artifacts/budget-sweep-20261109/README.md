# Budget sweep pilotA — training/model seal, test still blinded

The new user-authorized budget study uses one256-token prefix and measured
extra reasoning0/128/512/1536, with complete4096-token answers. The controller
fits220training questions (200saved +20fresh). Training20 produced160rollouts;
all160 official grades, token budgets and paired seeds reproduce. CPUrefit uses
`training_source.py`, the exact deployed2421938 snapshot, not the later expanded
trainer. Its source hash matches the frozen controller artifact.

`run/` currently contains only training data, the model/selection, registry,
frozen evaluation plan and configs. The20-question held-out pilot is running;
no held-out rollout/outcome has been extracted or inspected. All original
negative endpoints and the failed earlierCrossfit gate remain unchanged.

The user subsequently addedUSD10: total30, without resetting earlier expenses.
StudyB is separately registered before pilotA test scores are known. It adds100
fresh training and a disjoint200-question test bank, with matched budget-blind
ablation and a runtime-selected final test size. PilotA keeps its original guard.

[ProtocolA](../../docs/BUDGET_SWEEP_PROTOCOL.md) · [ProtocolB](../../docs/BUDGET_LARGE_PROTOCOL.md)
