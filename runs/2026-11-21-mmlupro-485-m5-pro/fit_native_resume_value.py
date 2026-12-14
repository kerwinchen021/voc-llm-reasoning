"""Estimate the value of resuming a forced stop from grouped source-only paired labels."""
from collections import Counter
import json
import sys
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
import portable_voc
from collect_sciq_word_reviews import roster
from combine_native_rotation_evidence import centered
from fit_sciq_short_purchase import deploy,folds,predict
from fuse_short_entry_answers import aligned
from measure_native_resume import CAP,training_inputs
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import options
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from voc_baseline.grading import grade_answer


def row(e,z,q,batch,tok):
    n=e["native"];i=e["i"]
    vals=options(q["question"]);numeric=centered(n["readout"]["scores"]);letters=aligned(e["entry"])
    def scores(x,i):
        return [x[i],float(np.diff(np.sort(x)[-2:])[0]),int(x.argmax()==i)]
    pre=np.r_[scores(numeric,i),scores(letters,i),n["length"]/256,n["gap"]/20,len(q["question"])/500,
              int(e["entry"][0]["choice"]==e["entry"][1]["choice"])]
    j=z["choice"] if z else i
    ro=centered(z["readout"]["scores"]) if z else numeric
    post=np.r_[pre,scores(ro,j),ro[j]-ro[i],numeric[j]-numeric[i],letters[j]-letters[i],len(z["suffix"])/CAP if z else 0]
    gold=[grade_answer(r"\boxed{"+v+"}",q["answer"],q["grader"]).correct for v in vals]
    assert sum(gold)==1
    bound=CAP+max(len(tok.encode(v+"}",add_special_tokens=False).ids) for v in vals)
    extra=z["extra"] if z else 0
    assert extra<=bound
    return dict(id=n["id"],seed=n["seed"],batch=batch,pre=pre,post=post,bound=bound,gen=e["gen"],total=e["total"],
        early=int(gold[i]),short=int(gold[j]),extra=extra,extra_total=z["extra_total"] if z else 0,
        disagree=j!=i,eligible=bool(z),original=None)


def fit(root):
    src=root/"short-option-rotation-development/mmlu-transfer/science-training/sciq"
    folder=src/"word-numbers";res=folder/"resume64"
    old={q["id"]:q for q in map(json.loads,(src/"train.jsonl").read_text().splitlines())}
    qs={**old,**{q["id"]:q for q in roster(folder,"training")}}
    tok=Tokenizer.from_file(str(portable_voc.MODEL.with_name("tokenizer.json")))
    au=read(res/"AUDIT.json");rows=[]
    for name,h,early in training_inputs(src,folder):
        actions=checked_batch(res/name,au["receipts"][name])
        assert h==actions["source"] and au["registration"]==actions["registration"]
        source,batch,_=name.split("-")
        for e in early:
            k=e["native"]["id"]
            rows.append(row(e,actions["rows"].get(k),qs[k],int(batch),tok))
    assert len(rows)==276
    by_form={"digit":[r for r in rows if r["id"] in old],"word":[r for r in rows if r["id"] not in old]}
    physical={}
    for label,group in by_form.items():
        sums={}
        for r in group:
            s=sums.setdefault(r["seed"],Counter())
            s.update(n=1,eligible=int(r["eligible"]),early=r["early"],after=r["short"],
                     fix=int(r["short"]>r["early"]),spoil=int(r["short"]<r["early"]),extra=r["extra"],extra_total=r["extra_total"])
        physical[label]=sums
    folds5=folds(rows,5);reports={};eligible_rows=[r for r in rows if r["eligible"]]
    for mode in ("adopt","direct"):
        allpred={}
        for f in range(5):
            tr=[r for r in eligible_rows if folds5[r["id"]]!=f]
            te=[r for r in eligible_rows if folds5[r["id"]]==f]
            for r,p in zip(te,predict(tr,te,mode),strict=True):allpred[r["id"],r["seed"]]=p
        reports[mode]={}
        for label,group in by_form.items():
            pred=np.array([allpred.get((r["id"],r["seed"]),(-1.,0.,0.)) for r in group])
            computed=deploy(group,pred,0.)
            oracle=deploy(group,[[r["short"]-r["early"],r["extra"]/1024.,1.] for r in group],0.)
            reports[mode][label]=dict(actual=computed["by_seed"],decisions=computed["decisions"],outcome_informed=oracle["by_seed"])
    eligible=all(s["correct"]>s["early"] for item in reports["adopt"].values() for s in item["actual"].values())
    atomic(res/"VALUE.json", dict(runner=hash_file(Path(__file__)),source=hash_file(res/"AUDIT.json"),training_only=True,
        physical=physical,folds=folds5,rules=reports,transfer=eligible,
        scope="Primary rule is nested post-purchase adoption with no extra margin. Direct adoption is a diagnostic. Predict gain and incremental generated cost using five question-bootstrap heads. Group both seeds by question in all folds. Credit 16 tokens per arrival and reserve the full maximum action before purchase. Require positive source gain in both seeds and forms before transfer. Outcome-informed ordering is an illustrative diagnostic, not a deployable optimum."))
    print("physical",physical)
    print("primary", {k:v["actual"] for k,v in reports["adopt"].items()},"eligible",eligible)


if __name__=="__main__":fit(Path(sys.argv[1]).resolve())
