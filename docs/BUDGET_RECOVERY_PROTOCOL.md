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

## Preserved inputs and registered implementation

The retrieval-only boot used144.935 seconds, rounded to145. Both instances
were stopped afterward; cumulative rounded allocation is38,640 seconds.
The original compressed run has SHA256
`1d17f495faaa5b13019f5b20c45a27b1b5ad91bb428b804717ca98f8566ccbcc`.
Only the choice-stage importer has opened selected metadata/causal-state files:
92 original prefixes and92 partial secondary replay records are preserved.
Original rollout bytes remain opaque; the original progress manifest reports
91 complete questions and728 rows. It does not report the final partial row count.

The recovery executor is `scripts/recover_budget_trial.py`; it writes only new
rollouts and a causal-state snapshot to a new segment. The original 92 prefix
records are copied byte-for-byte, including their saved policy choices/times.
`scripts/assemble_recovered_budget.py` requires every frozen eligible pair,
and writes a separately labeled derived composite. `scripts/audit_budget_recovery.py`
reconstructs this lineage before the ordinary grading/model/decision audit.
There is no manufactured original guest exit file.

`scripts/gcp_cloudshell_recover_budget.sh` permits a maximum10,000-second
session, with provider and earlier guest/phase stops. It creates no NAT and
uses cached frozen solver weights. Its wrapper and both Python executors must
be committed and pushed before launch. The same frozen D package is copied
and checked before a fresh complete CPU replay into the composite directory;
the original partial D directory is not overwritten.

The interrupted evaluation phase has conservative elapsed upper bound
9,864.327178 seconds (phase start through actual provider stop, including
initialization and the incomplete last question). Composite planning wall time
adds recovery segment elapsed time to this bound. This upper bound is used
only for the time-based conditional C planner; policy latency continues to
come from actual raw prefix/intervention/controller timings, not allocation.

## Transport interruption during recovery

The official Cloud Shell CLI lost its long-lived connection and retried the
outer command. The running-instance guard rejected that duplicate start; no
additional GPU was started. Direct Compute Engine CLI access confirmed that
the original guest continued, then its output stream closed after114 complete
questions. The first recovery segment reports177 new rows and zero rollout
errors. Its original files and interrupted manifest remain unchanged.

Continue only absent keys in a new segment using the same registered92f8717
Python executor, same workspace/solver/model/seed and all prior segments.
The same GPU allocation and earlier provider/guest deadlines remain in force.
The new detached wrapper runs under a transient systemd unit with VM-local
stdout/stderr, so an SSH disconnect cannot close the inference log stream.
This changes transport supervision, not inference or outcome-based selection.
The disconnected parent exit remains explicitly unknown in allocation records;
the detached wrapper records its own actual exit separately.

Subsequent C/resource provisioning can run the original frozen control scripts
from the local authenticated CLI. `gcloud_detached_adapter.py` passes ordinary
operations through, while placing only the long guest study command in an
idempotent systemd unit. Its log and atomic exit file stay on the VM; reconnects
only poll them. The original guest sources, model choices, budgets and accounting
remain frozen. The adapter records the command hash and propagates the observed
guest exit, without replaying a paid job after a transport failure.
