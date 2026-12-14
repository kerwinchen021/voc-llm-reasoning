# Full-budget selection: frozen secondary models, no test results yet

PilotA-informed method change; B/C outcomes remain uninspected. The original
B/C models,150-question primary and conditional50 supplement remain unchanged.
Two models refit the same320 training questions. The120 questions with all-budget
labels provide grouped5-fold selection at cap1536; old200 are fit-only.
Both selected text/ridge100/risk0 using training labels only. CV is for selection,
not independent confirmation. CPU reproduction passed; see exact proof.

52 new policies (24VoC,24Blind,4Confidence) will replay only causal prefixes on
the existing VM with zero additionalLLM calls. All models/choices are sealed
beforeB/C outcome inspection. This is secondary offline policy evaluation,
not another online primary trial. Same-VMCPU dispatch timing is retained.

[Protocol](../../docs/FULL_BUDGET_SELECTION_PROTOCOL.md)
