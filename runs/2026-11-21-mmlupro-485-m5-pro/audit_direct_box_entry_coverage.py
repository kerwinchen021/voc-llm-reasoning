"""Count the maximum reach of the added fallback using only the frozen entry decisions."""
from collections import Counter
import json
from pathlib import Path
import sys

from mmlupro_blind_option_vectors import atomic
from mmlupro_prompt_native_live import choose_entry
from mmlupro_v60_submitted_audit import read
import portable_voc


def run(root):
    prior=root/"mmlupro-prompt-batch-independent-fresh"
    config=read(prior/"REGISTRATION.json")
    weights_file=prior/config["candidate"]["weights"]
    assert portable_voc.hash_file(weights_file)==config["artifacts"][config["candidate"]["weights"]]
    weights=read(weights_file)
    study=root/"mmlu-author-unused-direct-fallback";other=root/"mmlu-author-dev-blind-fusion-replication"
    reserve=root/"mmlu-blind-fusion-holdout-protocol"
    locked=read(reserve/"PROTOCOL.json")
    previous=root/"cuda-blind-fusion-transport"/"FUTURE_RESERVE_PREFLIGHT.json"
    recorded=read(previous)
    def counts(path,digest,batches):
        assert portable_voc.hash_file(path)==digest
        rows=[{k:r[k] for k in ("id","question","category")} for r in map(json.loads,path.read_text().splitlines())]
        assert sorted(i for group in batches for i in group)==list(range(len(rows)))
        routes=Counter()
        for group in batches:
            routes.update(choose_entry([rows[i] for i in group],weights["entry_categories"],weights["folds"]["0"]["entry"]))
        return dict(n=len(rows),entry_counts=routes,max_possible_fallbacks_per_seed=routes["blind_112"])
    panels={}
    for tag,folder in (("previous_development",other),("fresh_development",study)):
        rc=read(folder/"REGISTRATION.json")
        panels[tag]=counts(folder/"cohort.jsonl",rc["roster_sha256"],[list(range(i,i+8)) for i in range(0,96,8)])
    assert panels["previous_development"]["max_possible_fallbacks_per_seed"]==35
    held={}
    for name,source in locked["panels"].items():
        result=counts(reserve/source["file"],source["prompts_sha256"],[g["offsets"] for g in source["schedule"]])
        assert result["entry_counts"]==recorded["panels"][name]["path_counts"]
        held[name]=result
    atomic(study/"ENTRY_COVERAGE.json",dict(development=panels,reserved=held,uses_outcomes=False,
       weights_sha256=portable_voc.hash_file(weights_file),prior_forecast_sha256=portable_voc.hash_file(previous),
       runner_sha256=portable_voc.hash_file(Path(__file__)),
       scope="The added Original70 rerun can fire only for an entry blind_112 with a directly produced option. Counts are upper bounds. The reserve had the same reported entry assignments before this rule was proposed. No reserved solutions or model outputs were opened; acceptance, cohort and policy unchanged."))
    print([(k,v['max_possible_fallbacks_per_seed']) for k,v in (panels|held).items()])


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
