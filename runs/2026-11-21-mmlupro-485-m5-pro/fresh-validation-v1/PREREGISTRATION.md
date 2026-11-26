# fresh-validation-v1 — independent validation on fresh questions (pre-registered 2026-11-26, before any model run)

User decisions (2026-11-26): enlarge the independent validation with fresh questions, keep the per-seed gate;
convert free-response numeric items to multiple choice with free2mc v3; use only the two TabMWP splits
(ASDiv/SVAMP dropped: used in earlier rounds whose item lists are not on this machine).

## Object (fixed in advance; no selection on these data)
- Primary: v60 bounded cascade **p64_c512** (native prefix 64, answer cap 512; code identical to voc-batch-5).
- Control: **Original70**, same RTX 4090 card type and image (Panfeng instance), same seeds.
- No secondary variant (keeps GPU time ≈ 15 h). No tuning, no re-selection after seeing outputs.

## Question sets (sets/, sha256 in BUILD_REPORT.json)
| Set | Source | Candidates | Dropped (no MC / near-duplicate) | Kept |
|---|---|---|---|---|
| tabmwp-free-test | TabMWP test, free_text, numeric | 5,376 | 198 / 127 | 1,600 |
| tabmwp-free-dev | TabMWP dev, free_text, numeric | 5,389 | 251 / 291 | 1,600 |
- Conversion: free2mc v3 (4 options in arithmetic progression, gold rank and step from SHA-256 of the id, shuffled display).
  Option-only guessing on the built sets: 24.6 % / 24.3 % / 24.5 % (test), 24.9 % / 24.6 % / 24.1 % (dev); chance 25 %.
- Exposure: word-trigram Jaccard ≥ 0.85 against 51,209 previously used prompts and 8,664 known ids (exported from the
  VoC runtime), plus trigram containment ≥ 0.85 against every question/prompt string in the runtime's research,
  artifacts and outputs files; plus within-build near-duplicates. 0 known ids (TabMWP free_text was never used).
- Selection: qualified items ordered by sha256("fresh-validation-v1/" + id); first 1,600 kept per set.
- The 105 sealed formal questions are not touched.

## Gate (unchanged)
For each set × seed cell (2 sets × seeds 103303, 103307 = 4 cells): Δaccuracy(p64_c512 − Original70) ≥ +0.10 pp
**and** generated-token saving ≥ 50 %. All cells reported; paired bootstrap 95 % CIs per cell and pooled.
Also reported: submitted input + generated tokens, wall time, per-question pairing.

## Runs
- `o70/` Original70 package panfeng-fresh-validation-v1-o70.zip (sha256 79e1cea5…), 3,200 questions × 2 seeds.
- `v60/` p64_c512 package panfeng-fresh-validation-v1.zip (sha256 54f7f103…), 3,200 questions × 2 seeds.
- Estimated RTX 4090 time ≈ 11–12 h (Original70) + ≈ 4 h (p64_c512), ≈ $6 at $0.383/h.
