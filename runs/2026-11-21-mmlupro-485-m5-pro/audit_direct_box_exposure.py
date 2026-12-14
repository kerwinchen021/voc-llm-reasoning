"""Check the frozen development roster against prior development and reserved prompt stems."""
from collections import Counter
import json
from pathlib import Path
import sys
from mmlupro_blind_option_vectors import atomic
from reserve_fresh_numeric_panels import CHOICES,SOURCE
import portable_voc


def run(root):
    study=root/"mmlu-author-unused-direct-fallback"
    roster=study/"cohort.jsonl"
    plan=json.loads((study/"REGISTRATION.json").read_text())
    assert portable_voc.hash_file(roster)==plan["roster_sha256"]
    def stems(paths):
        result={}
        for path in paths:
            for row in map(json.loads,path.read_text().splitlines()):
                if row["id"] in result:raise ValueError("Repeated id across supplied sources")
                result[row["id"]]=row["question"].rsplit(CHOICES,1)[0]
        return result
    old=[root/n/"cohort.jsonl" for n in ("mmlu-author-dev-blind-fusion-replication","mmlu-author-dev-cap432-live","mmlu-author-dev-paired-probe")]
    holdout_dir=root/"mmlu-blind-fusion-holdout-protocol"
    protocol=json.loads((holdout_dir/"PROTOCOL.json").read_bytes())
    reserved=[]
    for p in protocol["panels"].values():
        f=holdout_dir/p["file"]
        assert portable_voc.hash_file(f)==p["prompts_sha256"]
        reserved.append(f)
    source_files={"prior_mmlu_development":old,"reserved_independent_prompts":reserved}
    target=stems([roster]);tg={k:SOURCE.overlap.trigrams(v) for k,v in target.items()}
    audit={}
    for name,files in source_files.items():
        prior=stems(files)
        assert len(prior)==(224 if name=="prior_mmlu_development" else 105)
        assert not set(target)&set(prior)
        sg={k:SOURCE.overlap.trigrams(v) for k,v in prior.items()}
        near=SOURCE.overlap.nearest(sg,tg)
        normalized=lambda v:" ".join(v.casefold().split())
        norm={normalized(v) for v in prior.values()}
        audit[name]=dict(n=len(prior),exact_stem_matches=sum(normalized(v) in norm for v in target.values()),
            near_matches=sum(pair[1]>=SOURCE.overlap.CUTOFF for pair in near.values()),max_jaccard=max(pair[1] for pair in near.values()),
            source_sha256=[portable_voc.hash_file(f) for f in files])
    within=SOURCE.overlap.nearest(tg,tg)
    audit["within_panel"]=dict(near_matches=sum(pair[1]>=SOURCE.overlap.CUTOFF for pair in within.values()),
                               max_jaccard=max(pair[1] for pair in within.values()))
    atomic(study/"EXPOSURE_CHECK.json",dict(cutoff=SOURCE.overlap.CUTOFF,n=len(target),roster_sha256=plan["roster_sha256"],
         comparisons=audit,runner_sha256=portable_voc.hash_file(Path(__file__)),
         scope="Use only ids and question text; remove offered choices and use the original overlap tokenizer and three-word Jaccard. No reserved answers or outputs inspected."))
    print(audit)


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
