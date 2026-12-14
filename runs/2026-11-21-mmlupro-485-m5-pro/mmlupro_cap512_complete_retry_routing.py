"""Replay the locked continuation gate with complete independent retry coverage."""

import fcntl
import json
from pathlib import Path
import sys
from time import perf_counter

from mmlupro_cap512_continuation import NAME as CONTINUATION
from mmlupro_cap512_joint_routing import load_panel
from mmlupro_cap512_residual_routing import ACTIONS, RESTART, evaluate
from mmlupro_cap512_retry_coverage import NAME
from mmlupro_v60_submitted_audit import read
import portable_voc


def run(root):
    started = perf_counter()
    sources, batches, arrays, keys = load_panel(root,complete_retries=True)
    design, _, ledger, available, _, _, seeds = arrays
    arms = [ACTIONS.index(name) for name in ("restart_short", "blind_readout_224")]
    coverage = {int(seed):int(available[seeds==seed,arms[0]].sum()) for seed in set(seeds)}
    assert coverage == {103303:408,103307:395}
    assert all((available[:,action] == available[:,arms[0]]).all() for action in RESTART)
    control = read(root/CONTINUATION/"AUDIT.json")["result"]["nested"]["raw_capped_draft"]
    restricted = available.copy()
    restricted[:,[action for action in RESTART if action not in arms]] = False
    results = dict(two_independent_retries=evaluate(*arrays,control,restart_panel=(design,ledger,restricted)),
                   complete_menu=evaluate(*arrays,control))
    target = root/NAME
    tmp = target/"AUDIT.next"
    tmp.write_text(json.dumps(dict(states=len(keys),batches=batches,sources=sources,coverage=coverage,
        runner_sha256=portable_voc.hash_file(Path(__file__)),seconds=perf_counter()-started,
        results=results,scope="Reroute using outcomes of the same two independent prompts across every "
        "originally uncapped cap-512 answer. Preserve the audited continuation policy. Previously missing "
        "states have fresh physical measurements, not imputed outcomes. Every requested prefill, decode, "
        "and readout is charged. Both seeds of a question stay in the same held-out batch fold. "
        "No measured adaptive latency or independent holdout inference."),indent=2)+"\n")
    tmp.replace(target/"AUDIT.json")
    print(json.dumps({k:v["residual_correction"] for k,v in results.items()},indent=2))


if __name__ == "__main__":
    root = Path(sys.argv[1])
    if "--wait" in sys.argv[2:]:
        with (root/NAME/"worker.lock").open() as lock:
            fcntl.flock(lock, fcntl.LOCK_SH)
    run(root)
