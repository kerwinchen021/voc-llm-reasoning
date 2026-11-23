# What already-paid reasoning can replace

We rechecked the 256 capped answers that triggered VERIFY in the
896-question study. None already contained a legal final boxed answer
or a complete explicit numerical declaration that the original
selection missed. In ten cases the last verified arithmetic equality
evaluated to an offered option. Reusing that option preserves each
recorded grade and would remove 31 total generated tokens.

A second check examines the 1,194 paths that use the frozen reasoner.
Twenty-eight reached a natural end-of-thinking marker before
finalization. Twenty-four of those already had a valid boxed option
in the reasoning text. Reusing that paid option preserves the recorded
grade in all 24 and would remove 6,556 tokens, or 3.66 per question
across the full study. The small coverage limits its effect on overall
cost. This diagnostic identifies a path for a future live check with
a reasoner that completes thinking naturally more often.

A trace replay also retires finalization at its first complete numeric box
that matches exactly one offered option. It uses the first closing token that
allows the existing option validator to accept the answer. On the 512-question
study it retires 536 states, removes 1,193 tokens and gains one correct answer
across both seeds. On the 896-question study it retires 827 states, removes 2,413
tokens and preserves each recorded grade. The larger study gains 1.35 tokens
per policy execution across both seeds. These observations come from saved
generation traces. The diagnostic measures emitted tokens and correctness.

- [Capped finalization diagnostic](../outputs/stochastic-mathqa-official-validation-extension-v1-metal/PAID_FINAL_TEXT_DIAGNOSIS.json)
- [Natural completion diagnostic](../outputs/stochastic-mathqa-official-validation-extension-v1-metal/NATIVE_COMPLETION_DIAGNOSIS.json)
- [512-question paid traces and checksums](../outputs/stochastic-mathqa-official-validation-replication-v1-metal/AUDIT.json)
- [896-question paid traces and checksums](../outputs/stochastic-mathqa-official-validation-extension-v1-metal/AUDIT.json)
