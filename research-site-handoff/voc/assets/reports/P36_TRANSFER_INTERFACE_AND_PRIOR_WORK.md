# Transfer interface and closely related comparisons

Qwen3-1.7B and SmolLM3-3B are candidates for the initial three-model
evaluation after the Qwen3-0.6B result stabilizes. They test a larger
checkpoint in the same family and a model from another family. The pinned
author tokenizers support the single-token closing marker needed to bound
reasoning. SmolLM3 uses a different marker ID and interpolates the current
date into its default system prompt. Its evaluation will need a pinned
rendering date. Neither model has been run in this preflight.

| Model | Pinned revision | End-of-reasoning token |
| --- | --- | ---: |
| Qwen3-1.7B | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` | 151668 |
| SmolLM3-3B | `a07cc9a04f16550a088caea529712d1d335b0ac1` | 128003 |

Each transfer comparison will use the model's own native tokenizer and
matched decoding settings for both policies. The original Q head uses
explicit prefix features, so zero-shot reuse is an executable hypothesis.
An independently fitted head can test whether gains require model-specific
counterfactual training. Each model needs a baseline using the same
checkpoint, precision, executor, sampling, and test questions. A native
reasoning control under the same output cap can isolate the contribution of
each model's reasoning protocol from the frozen-Q reference. The local
MLX runtime has implementations for both candidate architectures.

BudgetThinker's authors release a trained 1.5B checkpoint and their
budget-token evaluation code. The pinned checkpoint and its
DeepSeek-R1-Distill-Qwen-1.5B source model support a same-backbone comparison
without training. The checkpoint and code revisions have been verified
through the authors' repository and the model registry.

Three closely related studies narrow the research claim.

| Prior work and what it establishes | Relevant controlled comparison |
| --- | --- |
| SelfBudgeter estimates a per-query budget and trains the reasoner with budget-guided GRPO. BudgetThinker teaches the model to interpret periodic remaining-budget signals during decoding. | With the reasoner and Q weights frozen, distinguish correct token demand forecasts from effective selection among STOP, CONTINUE, VERIFY, and RESTART. |
| DEER evaluates early exit using a model's confidence in an extracted trial answer and requires no additional training. | Compare this inexpensive termination control with the complete selection among continuing, verifying, restarting, and finalizing under the same model and measured costs. |
| Expanding LLM Reasoning measures value at stored restart steps. Its always-last policy is a strong reference, and randomized label ties correct a position bias in its analysis. | Hold the restart strategy and eligible actions fixed when testing a stochastic selector. A tied ranking alone does not imply an expected gain from randomizing between different computation actions. |
| ValueFormation compares stopping, drawing another candidate, or acquiring a proposal from another model. Its calibration transfers across multiple primary models. | Measure the value of selecting among actions within one frozen reasoner on the same prefixes. Test the effect of evidence scale and charge the separate controller's acquisition and deployment costs. |

- [Pinned tokenizer measurements](../research/stochastic_voc/cross-model-readiness-v1/TOKENIZER_AUDIT.json)
- [External checkpoint revisions](../research/stochastic_voc/cross-model-readiness-v1/EXTERNAL_CHECKPOINTS.json)
- [Qwen3-1.7B model card](https://huggingface.co/Qwen/Qwen3-1.7B)
- [SmolLM3-3B model card](https://huggingface.co/HuggingFaceTB/SmolLM3-3B)
- [SelfBudgeter](https://aclanthology.org/2026.findings-acl.1063/)
- [BudgetThinker](https://aclanthology.org/2026.findings-emnlp.1465/)
- [BudgetThinker author checkpoint and evaluation](https://github.com/MobileLLM/BudgetThinker)
- [Dynamic Early Exit in Reasoning Models](https://arxiv.org/abs/2504.15895)
- [Expanding LLM Reasoning](https://arxiv.org/abs/2610.05584)
- [Value-Conditioned Proposal Acquisition for Test-Time Reasoning](https://arxiv.org/abs/2611.02852)
