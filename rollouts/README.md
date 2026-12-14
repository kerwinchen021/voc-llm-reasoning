# Counterfactual rollouts

Implementation: `voc_controller/state.py`, `actions.py`, `pipeline.py`.

Run `python -m voc_controller collect --config configs/controller_pilot.json --output outputs/pilot-001`.
Each saved state contains exact token IDs and a stable ID. Eligible actions fork
from that state, repeat with recorded seeds, and follow a one-action-then-finalize
terminal policy. STOP/CONTINUE share the saved prefix; VERIFY appends bounded
arithmetic feedback; RESTART intentionally builds a fresh strategy prompt.

Generated tokens, submitted input tokens, inference/tool times and failures are
retained. Ground truth reaches the offline grader only. Full instructions,
limitations and compute handoff: [Panfeng progress](../docs/PANFENG_PROGRESS.md).
