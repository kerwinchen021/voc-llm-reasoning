# What limits the 896-question result

| Seed | Original70 correct | Arithmetic routing only | Complete 640-token cascade | Complete token saving |
| --- | ---: | ---: | ---: | ---: |
| 101971 | 563 / 896 | 584 / 896 | 576 / 896 | 47.29% |
| 101977 | 572 / 896 | 578 / 896 | 570 / 896 | 46.74% |

The arithmetic-only reconstruction holds the measured original outcome
whenever the program route abstains. It adds 27 correct answers across the
two seeds and saves 276.37 generated tokens per question. The bounded
finalization policy saves a further 164.00 tokens per question and gives up
eight of those correct answers in each seed. The second seed gains six
from routing and loses eight on the remaining path, yielding a net loss
of two. On the 104 questions where that seed ends with VERIFY, it changes
38 baseline correct answers to 25 candidate correct answers. That subgroup
is defined by the observed path. Conditional RESTART recovers four answers
at a cost of 2,497 tokens over the full paired study.

The two seeds together generate 889,232 tokens. Halving the original
1,678,372 tokens would require 50,046 further tokens of savings. Across
the 116 measured native CONTINUE actions, mechanically capping each
existing continuation at 256 tokens would remove at most 29,169 of those
tokens from the continuation step itself. This calculation holds later
answer and repair costs fixed. Shorter reasoning can change those costs
and correctness, so the running 256- and 384-token development comparison
measures the effects directly. Stronger accuracy at the 640-token boundary
and savings on other paths both matter for the 50% target.

The lower-wording-overlap subgroup contains 260 questions. On those
questions the complete policy adds 3.46 percentage points
[−1.34, +8.33], with seed gains of +4.62 and +2.31, and uses 48.41%
fewer generated tokens. The 636 higher-overlap questions show −0.55
points [−3.29, +2.20] with 46.47% generated-token savings. These
intervals support treating the difference between subgroups as a
replication question.

- [Complete paired audit](../outputs/stochastic-mathqa-official-validation-extension-v1-metal/AUDIT.json)
- [Per-seed decomposition](../outputs/stochastic-mathqa-official-validation-extension-v1-metal/PER_SEED_DIAGNOSIS.json)
- [Registered wording sensitivity](../outputs/stochastic-mathqa-official-validation-extension-v1-metal/NEAR_DUPLICATE_SENSITIVITY.json)
