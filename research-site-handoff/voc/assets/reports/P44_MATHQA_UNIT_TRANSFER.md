# Paired MathQA evaluation with explicit units

Qwen3-0.6B FP16 runs 816 distinct MathQA questions with two inference seeds
under the frozen Original70 Q estimator. The experiment regrades 3,744
physical outputs across 102 eight-question groups. Both policies execute on
groups whose percent-template admissions change. A shared execution supplies
the two candidate results when their paths agree throughout a group.

| Policy | Accuracy | Generated tokens per question | Seconds per question |
| --- | ---: | ---: | ---: |
| Original70 | 63.36% | 885.08 | 5.796 |
| 640-token cascade | 63.91% | 578.69 | 3.398 |
| Cascade with percent templates | 65.38% | 549.08 | 3.333 |

The percent arm improves accuracy by 2.02 points [0.31, 3.80], with seed
effects of +1.35 and +2.70 points. It saves 37.96% [34.63, 41.22] of generated
tokens, 21.56% [18.28, 24.85] of submitted plus generated tokens, and 42.50%
[38.21, 46.33] of elapsed time. The unchanged cascade gains 0.55 points
[−0.98, +2.08] with seed effects of +0.25 and +0.86 points and saves
34.62% of generated tokens. The timing slice after the peer workload exit
was confirmed covers 504 questions and gives 44.18% elapsed-time savings
for the percent arm.

Across the 33 added admissions and two seeds, the template route answers
62 of 66 draws correctly. Original70 answers 38 and the unchanged cascade
answers 36. The added route gives 26 more correct answers than the cascade
in these 66 draws. Different batching on unchanged routes contributes two
fewer correct answers and 382 extra generated tokens. The whole-policy change
against the unchanged cascade is +1.47 points [0.67, 2.33] and 5.12% fewer
generated tokens.

The prespecified 1,712-question pool compares the unchanged cascade across
both cohorts. It gains 0.58 points [−0.91, +2.10] and saves 41.28% of generated
tokens. The four seed effects are +1.45, −0.22, +0.25, and +0.86 points. The
415 lower-wording-overlap questions show +2.53 points [−0.85, +5.91] and 45.46%
fewer generated tokens. The corresponding effect on the 1,297 higher-overlap
questions is −0.04 points [−1.66, +1.60] with 39.91% fewer generated tokens.

On the percent arm's generative paths, the existing forecast improves from
32.42% WAPE at the initial query to 20.63% after observing the native prefix
and Q action. On the unchanged cascade's 1,256 still-active finalizations,
remaining-cost WAPE at the answer's token 128 falls from 62.93% using the
earlier Q forecast to 61.08% using the new checkpoint. The paired change is
−1.85 points [−3.53, −0.16]. A reservation calibrated to cover 90% of
questions covers 91.99% of the 649 questions contributing active traces.

The percent arm needs another 106.54 generated tokens per question removed
to reach 50% savings across this cohort. The separately registered
short-CONTINUE test has 129 active contexts on the unchanged cascade. Cutting
those steps by 256 tokens could remove at most 20.24 tokens per question
directly, before changes in finalization or retry costs. The paired generation
test measures those downstream costs and any accuracy change.

On the percent arm, a question averages 196.08 native prefix tokens,
88.27 native Q-action tokens, 263.09 finalization tokens, and 1.65 tokens
from the bounded terminal rescue calls. Finalization after a native STOP
alone accounts for 328,678 generated tokens across 961 of the 1,632 policy
executions. The 1,250 generative paths mean reaching the 50% whole-cohort
target would require approximately 139 fewer generated tokens per fallback
question if the arithmetic coverage stays fixed.

- [Complete paired audit](../outputs/stochastic-mathqa-uniform-unit-extension-v1-metal/AUDIT.json)
- [Submitted and generated tokens](../outputs/stochastic-mathqa-uniform-unit-extension-v1-metal/SUBMITTED_TOKENS_AUDIT.json)
- [Batch-route attribution](../outputs/stochastic-mathqa-uniform-unit-extension-v1-metal/BATCH_ROUTE_ATTRIBUTION.json)
- [Pooled frozen-policy audit](../outputs/stochastic-mathqa-uniform-unit-extension-v1-metal/COMBINED_FIXED_POLICY_AUDIT.json)
- [Pooled wording sensitivity](../outputs/stochastic-mathqa-uniform-unit-extension-v1-metal/COMBINED_WORDING_AUDIT.json)
- [Staged forecast audit](../outputs/stochastic-mathqa-uniform-unit-extension-v1-metal/STAGED_COST_AUDIT.json)
