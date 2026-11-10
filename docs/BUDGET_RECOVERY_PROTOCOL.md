# Outcome-blind recovery after provider preemption

The expanded B experiment was interrupted by a provider-confirmed Spot
preemption at 2026-11-10 01:12 UTC. Its original 150-question plan, models,
sampling, paired interventions and primary comparisons remain frozen. This
protocol is recorded before inspecting B correctness or answer outputs.

1. Retrieve and hash the original persistent files without modifying them.
   A short retrieval-only boot is allowed under a provider maximum duration
   and guest shutdown guard. It performs no model generation. All allocated
   boot, idle and transfer time counts against the same cumulative USD30 cap.
2. Commit causal prefixes and saved policy choices before outcome analysis.
   An automated structural scan may inspect IDs, budget/repeat keys and JSON
   record completeness, but may not select retries using answers/correctness.
   Hashing/copying opaque outcome bytes does not authorize inspecting results.
3. Register the recovery implementation before generation. Reuse every complete
   original state and rollout byte. In particular, finish any partially forked
   question using its saved prefix, not a regenerated prefix. Generate only
   absent `(state_id, budget, repeat)` pairs and remaining planned questions in
   their original seed-42 order, using the original frozen inference core,
   backend revision, model weights, policy helper and seeds. Do not retrain.
4. Preserve a partial trailing JSONL record separately and identify its byte
   extent; it is not a complete observation. Reject duplicate keys, unexpected
   cohort members and failed completed observations rather than silently
   substituting a favorable retry. Record every additional interruption as a
   separate immutable segment.
5. A derived composite is allowed only after all 150 planned questions and
   eligible repeated interventions exist. It must carry explicit segment
   hashes and recovery provenance. Never change the original interrupted
   manifest, write a fake original exit code, or describe it as an uninterrupted
   run. Keep recovery allocation separate from per-request inference timing.
6. Retain the original partial D secondary choices. Any fresh complete same-VM
   CPU replay uses the already sealed D models and a separate output directory,
   and is described as replay after generation, before outcome inspection.
   No LLM calls are made by that replay.
7. C remains conditional on complete B coverage and the registered time-only
   planner. New cost/latency experiments retain their separate fresh development
   cohort and cannot replace B's held-out primary result.

The provider timestamps imply 13,438.773 seconds for interrupted B, rounded
up to 13,439. Together with 25,056 prior seconds this is 38,495 seconds of
the 61,200-second conservative current-round allowance. The USD10 prior-round
reserve and USD3 network/storage reserve remain; this is a spending guard,
not a provider invoice. Missing guest exit status remains unknown, supported
by matching provider preemption evidence, never recorded as zero.
