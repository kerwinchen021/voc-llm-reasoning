# Repair after an invalid early end on MathQA

We use 125 previously paid STOP finalization states that end without a
legal boxed option, including 53 ordinary and 72 equation-cue states.
Each state gets two fresh draws with a capped VERIFY call. When VERIFY
returns an invalid option, a separately seeded RESTART starts from the
original question. Q and the reasoner remain frozen.

| Starting finalization | New draws | Net added correct answers | Added generated tokens per draw | Component time |
| --- | ---: | ---: | ---: | ---: |
| Ordinary suffix | 106 | 20 | 71.32 | 67.46 s |
| Equation cue | 144 | 35 | 67.35 | 80.77 s |

VERIFY produces eight legal options and three correct answers in 250
calls. The 242 subsequent scratch restarts produce 54 correct answers.
One pre-intervention output receives a correct grade despite lacking a
legal box. Across both repeats on that state, the audit charges both
prior successes in the net change. The components use 17,259 generated
tokens and 148.23 seconds in total.

The predeclared grouped-fold replay finds 52 exact eligible paths.
Across 104 repair draws on those paths, every VERIFY is invalid and
RESTART recovers 19 answers. The 104 VERIFY calls consume 388 generated
tokens and reuse the submitted prefix. Per-repeat complete generated
token savings are approximately 49.71%. The two checkpoint-seed effects
against Original70, averaging both repair draws, are +2.96 and −0.22
percentage points. The weaker seed is 0.32 points below the +0.10 target.
The generated-token savings are 0.29 points below 50%.

The reserved non-math MMLU-Pro test keeps the frozen cue fit at native
STOP, tries direct RESTART when finalization stops without a legal
numeric box, and retains VERIFY at the cap followed by conditional
RESTART. It measures three complete policies over 485 independent
questions and two new seeds. Direct RESTART bypasses the repeated
VERIFY prompt on the naturally ended paths. The new experiment measures
how often that shortcut yields correct answers and its actual cost.

- [Physically sampled rescue branches](../outputs/stochastic-mathqa-early-eos-rescue-v1-metal/AUDIT.json)
- [Replay on exact held-fold paths](../outputs/stochastic-mathqa-early-eos-rescue-v1-metal/POLICY_REPLAY.json)
- [Non-math prospective registration](../research/stochastic_voc/mmlupro-numeric-cross-subject-v1/REGISTRATION.json)
