# Fixed LYNX implementation audit

Source: [official repository](https://github.com/farukakgul/LYNX), revision
`e62c6c2f1b9b07bceb86d44cc6c58a416ffb116f`.

This is a static implementation audit with four isolated CPU checks of its
quantile helper. No model inference, training, calibration, or performance
replication was executed. File hashes and file/line evidence are in `AUDIT.json`.
No upstream code is vendored; no tracked license file was found at this revision.

The main boundaries for a fair implementation are:

- The evaluator generates or reads a complete trajectory and then computes
  hidden states before replaying exit choices. Its exit-token counter therefore
  does not measure physical deployment latency.
- Hidden features include the final cue token, but the forced answer drops
  that token. An online variant must count the generated cue even when discarded.
  Decode/re-tokenize behavior also needs a prompt-token audit.
- The default probe uses scaled intermediate/last-layer states and a weighted
  256/64 MLP. Internal validation partitions event rows, so our main evidence
  requires an explicitly named adaptation with question-level partitions.
- The calibration helper clips the finite-sample rank to the sample count. For
  n=3 and delta=.05 it returns .9 on the inspected scores; the augmented
  split-conformal boundary is infinity. A corrected version must be named as an
  adaptation rather than described as an unchanged reproduction.
- Cue substrings, synthetic training events, a 64-token greedy final answer,
  and forcing-input token charges differ from the current fixed-cap study.
  Training/calibration data, event semantics, output costs and physical overhead
  must be frozen and reported explicitly.

Class-conditional event-set coverage does not alone establish selected-stop
accuracy or simultaneous error control over a question's adaptive visits.
The source findings are reproduction constraints, not performance judgments.
