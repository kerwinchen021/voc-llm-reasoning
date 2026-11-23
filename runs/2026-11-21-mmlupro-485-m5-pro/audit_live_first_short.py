"""Reconcile observed branch decisions, outcomes and charges against the pre-run replay."""
from collections import Counter,defaultdict
from pathlib import Path
import sys

import numpy as np
from scipy.stats import binomtest

from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_v60_submitted_audit import read
from probe_prompt_option_margin import PANELS
import portable_voc


def run(root):
    study=root/"first-short-transfer-development";live=study/"live";audit=read(live/"AUDIT.json")
    replay=read(study/"RECOURSE_TRANSFER.json")
    decisions={(r["id"],r["seed"]):r["restart"] for r in replay["decisions"]}
    full=root/PANELS[1]/"metal";m=read(full/"manifest.json")
    results=defaultdict(Counter);deltas=defaultdict(list);returned=set()
    for name,digest in audit["receipts"].items():
        batch=checked_batch(live/name,digest);seed=batch["seed"];arms=batch["arms"]
        baseline=checked_batch(full/"batches"/name,m["receipts"][name])["arms"]["original70"]
        subset={r["problem_id"]:r for r in (arms["candidate"]["fallback"] or {"rows":[]})["rows"]}
        for c,a,b in zip(arms["candidate"]["rows"],arms["original70"]["rows"],baseline["rows"],strict=True):
            k=c["id"],seed;assert k not in returned and k==(a["problem_id"],a["seed"])==(b["problem_id"],b["seed"])
            returned.add(k);restart=c["action"]=="original_restart"
            assert restart==decisions[k]==(k[0] in subset)
            assert (a["correct"],a["output_tokens"],a["input_tokens_submitted"])==(b["correct"],b["output_tokens"],b["input_tokens_submitted"])
            deltas[seed].append(int(c["correct"])-int(a["correct"]))
            r=results[seed]
            if restart:
                small=subset[k[0]]
                r.update(restarts=1,subbatch_gen_delta=small["output_tokens"]-a["output_tokens"],
                         subbatch_total_delta=small["output_tokens"]+small["input_tokens_submitted"]-a["output_tokens"]-a["input_tokens_submitted"],
                         subbatch_correct_changed=int(bool(small["correct"])!=bool(a["correct"])))
            else:r.update(accepted_first=1)
    assert returned==set(decisions)
    for s,counts in results.items():
        current=audit["by_seed"][str(s)]["candidate"];past=replay["by_seed"][str(s)]
        assert counts["subbatch_gen_delta"]==current["generated"]-past["generated"] and counts["subbatch_total_delta"]==current["total"]-past["total"]
        delta=np.array(deltas[s]);wins=int((delta>0).sum());losses=int((delta<0).sum());n=len(delta)
        # Paired resampling uses a whole question within this seed. No cross-seed pooling.
        rng=np.random.default_rng(s)
        boot=delta[rng.integers(n,size=(20000,n))].mean(axis=1)
        counts.update(wins=wins,losses=losses,ties=n-wins-losses)
        counts["accuracy_delta_pp"]=100*float(delta.mean())
        counts["paired_bootstrap_95_pp"]=(100*np.quantile(boot,[.025,.975])).tolist()
        counts["mcnemar_two_sided_p"]=binomtest(wins,wins+losses,.5).pvalue if wins+losses else 1.
    atomic(live/"RECONCILED.json",dict(independent=False,by_seed=results,source=portable_voc.hash_file(live/"AUDIT.json"),
           replay=portable_voc.hash_file(study/"RECOURSE_TRANSFER.json"),runner=portable_voc.hash_file(Path(__file__)),
           scope="The actual baseline reproduces the old matched full-batch control on every state. Replayed decisions equal live decisions. Compare full-batch Original70 vs actual selected-subset calls when restarted. Uncertainty is descriptive on the 32 previously exposed development questions."))
    for seed, result in results.items():
        print(seed, dict(result))


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
