# Independent MATH-500 evaluation on 50 additional hard questions

We selected this follow-up after reviewing the initial 50-question study. Its primary comparison is frozen VoC Gain/Cost versus fixed RESTART on 50 previously unevaluated Level 4–5 problems. The new cohort contains 27 Level 4 and 23 Level 5 problems. It can test whether the controller helps on fresh hard questions. A new difficulty-by-policy interaction would also require fresh easier problems.

## Selection and scoring

1. Read the test split of `HuggingFaceH4/MATH-500` at revision `6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be`. Shuffle its original rows using Python `random.Random(42).shuffle`. Skip the first 50 (the original study), then take the first 50 remaining rows whose official level is 4 or 5. The SHA-256 of the ordered new ID file is `93079f574baaef38c817ffb92c8c1ae7b9d6b4ee7e1ebf1964b3f3152d52fdd7`. Prefix each ID with `math500:` and end every line with a newline.
2. Use the same frozen Qwen3-0.6B, four-action controller, confidence policy, SelfAssess and fixed budgets as the initial evaluation. Keep the 256-token decision checkpoint, 512-token action step, 4,096-token answer cap, two paired action repeats and one fixed-budget CoT answer per question per budget. Freeze all evaluation settings before collecting the new scores. [Original protocol](ZHUOWEI_MATH50.md)
3. Report the paired difference in correctness between the controller and fixed RESTART on the new 50. Report generated-token and solver-time differences with full policy overhead. Average repeats within each question and pair results by problem ID. Use 20,000 question-level bootstrap draws with seed 42 for exploratory 95% intervals. Preserve invalid answers in the denominator.
4. Show how often the controller chooses an action other than RESTART. Report the original 26 hard questions and the combined 76 hard questions separately from the new 50. Level-specific results are descriptive. Adding a hard-only cohort changes the difficulty distribution of the overall 100 questions.

[Results for the prespecified 50 hard questions](../artifacts/zc-math-hard50/README.md)
