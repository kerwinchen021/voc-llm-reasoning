"""Stage an action-value training cohort without inspecting any new outcomes."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
from reserve_fresh_numeric_panels import CHOICES,SOURCE
import portable_voc

NAME="mmlu-next-action-training"


def run(root):
    base=root/"mmlu-author-nontest-development";src=read(base/"EXPOSURE_AUDIT.json");source=base/src["cohort"]
    assert src["role"]=="development_only" and portable_voc.hash_file(source)==src["cohort_sha256"]
    corpus={r["id"]:r for r in map(json.loads,source.read_text().splitlines()) if r["source_split"]=="auxiliary_train"}
    old={};arc={};files={}
    def load_stems(f,out):
        files[str(f.relative_to(root))]=portable_voc.hash_file(f)
        for r in map(json.loads,f.read_text().splitlines()):
            out[r["id"]]=SOURCE.overlap.trigrams(r["question"].rsplit(CHOICES,1)[0])
    for f in sorted(root.glob("*/cohort*.jsonl")):
        if f.parent in (base,root/NAME,root/"next-author-numeric-reserve"):continue
        load_stems(f,old)
        if f.parent.name=="arc-author-train-numeric-development":load_stems(f,arc)
    reserved=root/"mmlu-blind-fusion-holdout-protocol"
    hold={}
    for r in read(reserved/"PROTOCOL.json")["panels"].values():
        f=reserved/r["file"];assert portable_voc.hash_file(f)==r["prompts_sha256"];load_stems(f,hold)
    assert len(hold)==105 and len(arc)==30
    aliases={pair[0] for panel in read(root/"arc-author-train-numeric-development"/"AUDIT.json")["panels"].values()
             for pair in panel["mmlu_bank_matches"].values()}
    allowed={qid:SOURCE.overlap.trigrams(r["question"].rsplit(CHOICES,1)[0]) for qid,r in corpus.items()
             if qid not in old and qid not in aliases and qid not in hold}
    a=SOURCE.overlap.nearest(old,allowed);b=SOURCE.overlap.nearest(hold,allowed);c=SOURCE.overlap.nearest(arc,allowed)
    ceiling=SOURCE.overlap.CUTOFF
    distinct=[k for k in allowed if allowed[k] and max(a[k][1],b[k][1])<ceiling]
    ordering=sorted(distinct,key=lambda k:(c[k][1],sha256(k.encode()).digest()))
    selected=[];strata=[]
    for bucket in range(4):
        keys=ordering[bucket*len(ordering)//4:(bucket+1)*len(ordering)//4]
        chosen=[]
        for k in sorted(keys,key=lambda k:sha256((NAME+"|"+k).encode()).digest()):
            grams=allowed[k]
            if all(len(grams&allowed[i])<ceiling*len(grams|allowed[i]) for i in selected):
                selected.append(k);chosen.append(k)
                if len(chosen)==32:break
        assert len(chosen)==32
        strata.append(dict(ids=chosen,eligible=len(keys),min_similarity=c[keys[0]][1],max_similarity=c[keys[-1]][1]))
    # Shuffle fixed batch membership independently of the neighborhood bins.
    selected.sort(key=lambda k:sha256(("batch|"+k).encode()).digest())
    out=root/NAME;out.mkdir(exist_ok=True);roster=out/"cohort.jsonl"
    payload="".join(json.dumps(corpus[k],ensure_ascii=False)+"\n" for k in selected)
    seal=dict(model_run=False,development_only=True,source_sha256=src["cohort_sha256"],comparison_hashes=files,
        n=len(selected),source_partition="auxiliary_train",eligible=len(distinct),strata=strata,roster_sha256=sha256(payload.encode()).hexdigest(),
        max_nearest_holdout=max(b[k][1] for k in selected),max_nearest_prior=max(a[k][1] for k in selected),excluded_arc_aliases=len(aliases),
        runner_sha256=portable_voc.hash_file(Path(__file__)),purpose="Counterfactual action-value training, not acceptance. Equal numbers from four prompt-similarity quartiles to the exposed ARC training questions. No labels or outcomes used in selection. Frozen seed IDs 103303/103307 and batches of 8. No model run or new GPU claim.",
        seeds=[103303,103307],batch_size=8)
    if roster.exists():assert roster.read_text()==payload and read(out/"AUDIT.json")==seal
    else:roster.write_text(payload);atomic(out/"AUDIT.json",seal)
    print(len(distinct),len(selected),seal["excluded_arc_aliases"],seal["max_nearest_holdout"],seal["max_nearest_prior"])


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
