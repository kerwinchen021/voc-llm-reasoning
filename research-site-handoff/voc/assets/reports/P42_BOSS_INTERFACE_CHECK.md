# Running the BOSS author prompts on the local reasoner

The local interface probe completes 64 model calls on eight development
questions. It uses the author-generated solving and judging prompts,
with either the plain prompt or Qwen3's chat template. The audit
reconstructs all submitted and generated token IDs, prompt hashes, caps,
generation parses, and vote counts.

| Interface | Parsed generations | Votes accepted by the author's first-letter rule | Exact A or B | Measured call time |
| --- | ---: | ---: | ---: | ---: |
| Plain prompt | 15 / 16 | 3 / 16 | 0 / 16 | 174.39 s |
| Qwen3 chat template | 6 / 16 | 6 / 16 | 0 / 16 | 142.51 s |

The plain prompt produces more parseable answers. The chat template
produces more usable pairwise votes under the four-token judge cap.
Both interfaces need further attention before a fair comparison of
the complete scheduling policy. This run supplies interface behavior
and measured costs. The questions carry no gold answers in the probe.

- [Actual prompt and token audit](../outputs/boss-interface-v1-metal/AUDIT.json)
- [Bounded interface protocol](../research/stochastic_voc/boss-interface-v1/PROTOCOL.json)
