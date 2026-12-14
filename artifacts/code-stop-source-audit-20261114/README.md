# CoDE-Stop source audit

Static inspection of official commit `d21164a3562c1ccfff58508cb814b9fb7b0f8170` under its MIT license. No inference was executed and no measured comparison is reported.

The source uses cached-trajectory replay, token-ID cue matching, up to 21 greedy probe tokens, a strict threshold comparison, optional rollback, and a 30-token final generation limit. The degeneration computation additionally filters confidence decreases and defaults to logarithmic probabilities. These details must be preserved or explicitly identified as adaptations.

A one-token probe can reach a zero denominator in the upstream confidence formula; an adapter needs an explicit boundary test. Cost accounting must retain every discarded probe and all work before rollback, while distinguishing generated tokens from forced input suffixes and from physical latency.

See `AUDIT.json` for hashes and the inspected functions. This artifact prepares a prospective external control and does not assert successful reproduction.
