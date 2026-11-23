"""Learn from historical counterfactual direct short answers whether to adopt a paid Original70 result."""
from collections import Counter,defaultdict
from pathlib import Path
import json
import sys
import numpy as np
from sklearn.linear_model import Ridge
from mmlupro_blind_option_vectors import atomic
from mmlupro_bounded_correction import proposal
from mmlupro_first_pass_blind import archived_rows,historical
from mmlupro_initial_cap_checkpoint import controls,checked_batch
from mmlupro_route_confirmation import options
from mmlupro_v60_submitted_audit import read
from voc_baseline.grading import grade_answer,numeric_value
import portable_voc


def case(question,cheap,old):
    offered=options(question["question"])
    assert cheap in offered
    answer=(old["raw"].get("answer") or {}).get("text","")
    later=proposal(answer,offered)
    if later==cheap:return None
    # All inputs to x are available after both answers have been paid for.
    numbers=sorted(numeric_value(o) for o in offered)
    v=numeric_value(cheap);w=numeric_value(later) if later is not None else v
    prefix=old["original_state"]["text"] or ""
    reasoning=(old["raw"].get("continuation") or {}).get("text","") or ""
    out=old["raw"]["answer"] or {}
    x=np.array([later is not None, np.log1p(old["output_tokens"]),np.log1p(len(out.get("token_ids",[]))),
                old["original_action"]=="RESTART",old["original_action"]=="CONTINUE",
                len(offered),len(cheap),len(later) if later else 0, np.log1p(abs(float(v))),np.log1p(abs(float(w))),
                numbers.index(v)/(len(numbers)-1),numbers.index(w)/(len(numbers)-1),v.denominator==1,w.denominator==1,
                cheap in prefix, bool(later and later in prefix),cheap in reasoning,bool(later and later in reasoning)],float)
    short_hit=int(grade_answer(r"\boxed{"+cheap+"}",question["answer"],question["grader"]).correct)
    full_hit=int(grade_answer(answer,question["answer"],question["grader"]).correct)
    assert full_hit==old["correct"]
    return x,full_hit-short_hit


def train_data(root):
    studies={};sources={}
    for panel in ("477","485"):
        refs,bank,_,batches=controls(root,panel);sources.update(refs)
        if panel=="477":
            arcs,refs=historical(root);sources.update(refs)
            full=read(root/"mmlupro-477-full-batch-development"/"AUDIT.json")
        else:
            arcfile=root/"mmlupro-first-pass-blind-485-development"/"AUDIT.json";arcs=read(arcfile)
            sources[str(arcfile.relative_to(root))]=portable_voc.hash_file(arcfile)
        cases=[]
        for name,ids,seed,short,_,ctrl in batches:
            if panel=="477":draws=archived_rows(root,arcs,full,name,ids,seed,short)
            else:
                f=arcs["batches"][name];block=checked_batch(root/f["path"],f["sha256"])
                assert block["ids"]==ids and block["seed"]==seed
                draws=block["rows"]
            for key,draw,old in zip(ids,draws,ctrl["rows"],strict=True):
                assert key==old["problem_id"] and seed==old["seed"]
                cheap=draw["profiles"]["112"]["direct_choice"]
                if cheap is not None:
                    row=case(bank[key],cheap,old)
                    if row is not None:cases.append((key,seed,*row))
        studies[panel]=cases
    return studies,sources


def fit(cases):
    count=Counter(k for k,*_ in cases)
    weight=np.array([1/count[k] for k,*_ in cases])
    x=np.array([v for _,_,v,_ in cases]);y=np.array([s for *_,s in cases])
    center=np.average(x,axis=0,weights=weight);scale=np.maximum(.1,np.sqrt(np.average((x-center)**2,axis=0,weights=weight)))
    model=Ridge(alpha=30.).fit(((x-center)/scale).clip(-5,5),y,sample_weight=weight)
    return dict(center=center.tolist(),scale=scale.tolist(),weight=model.coef_.tolist(),intercept=float(model.intercept_))


def gain(row,model):
    return float(((row-model["center"])/model["scale"]).clip(-5,5)@model["weight"]+model["intercept"])


def run(root):
    panels,refs=train_data(root)
    cross={}
    for target,source in (("477","485"),("485","477")):
        model=fit(panels[source])
        rows=panels[target]
        cross[target]=dict(states=len(rows),distinct_questions=len({r[0] for r in rows}),
                           retained=sum(gain(x,model)<=0 for _,_,x,_ in rows),
                           delta_vs_accepting_all=sum(-d for _,_,x,d in rows if gain(x,model)<=0))
    model=fit(panels["477"]+panels["485"])
    results={}
    for new,folder in ((False,"mmlu-author-dev-blind-fusion-replication"),(True,"mmlu-author-unused-direct-fallback")):
        study=root/folder
        bank={r["id"]:r for r in map(json.loads,(study/"cohort.jsonl").read_text().splitlines())}
        out=study/"metal" if new else root/"mmlu-author-dev-direct-short-fallback"
        audit=read(out/("RECONCILED.json" if new else "AUDIT.json"))
        hashes=audit["receipt_hashes"] if new else audit["receipts"]
        stats=defaultdict(Counter)
        for name,digest in hashes.items():
            rec=checked_batch(out/"batches"/name,digest);seed=str(rec["seed"])
            if new:
                cand=rec["arms"]["direct_box_fallback"];reference=cand["fallback"]
                if not reference:continue
                base=cand["base"]
            else:
                reference=rec["original"]
                base=checked_batch(study/"metal"/"batches"/name,rec["source"])["arms"]["fusion112"]
            original={r["id"]:r for r in base["rows"]}
            for old in reference["rows"]:
                key=old["problem_id"];first=original[key]
                cheap=proposal(first["answer"],options(bank[key]["question"]))
                row=case(bank[key],cheap,old)
                stats[seed].update(direct=1)
                if row is None:continue
                x,d=row;keep=gain(x,model)<=0
                stats[seed].update(disagree=1,keep=int(keep),delta_vs_always_accept=-d if keep else 0)
        for seed,row in stats.items():
            fixed=audit["by_seed"][seed]["arms"]["direct_box_fallback"]["correct"] if new else audit["by_seed"][seed]["policy_correct"]
            row["replayed_correct"]=fixed+row["delta_vs_always_accept"]
        results[folder]=stats
    report=dict(independent=False,cross_source=cross,training_states=sum(map(len,panels.values())),fitted=model,by_panel=results,
                  sources=refs,runner_sha256=portable_voc.hash_file(Path(__file__)),
                  scope="Fit on disagreements after a directly boxed short answer on all available 477/485 questions regardless of historical entry selection. Same total weight per question, fixed ridge alpha 30. Retain the short answer when predicted incremental correctness is nonpositive. Both branches are fully paid; offline answer replay, no new inference or measured end-to-end speed.")
    atomic(root/"mmlu-author-unused-direct-fallback"/"metal"/"PAID_ANSWER_SELECTOR.json",report)
    print(cross);print({k:dict(v) for k,v in results.items()})


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
