"""Transfer error and restart forecasts from archived 112-token greedy short drafts."""
from pathlib import Path
import json
import sys

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import roc_auc_score
from tokenizers import Tokenizer

from fit_action_training_phase1 import folds
from fit_sequential_short_vote import observe
from fit_short_repair_value import data,fit,predict,evaluate
from mmlupro_blind_option_vectors import atomic
from mmlupro_exact_correction import stem
from mmlupro_first_pass_blind import cost
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_v60_submitted_audit import read
from reserve_fresh_numeric_panels import SOURCE
from run_short_draft_repair import prepare
import portable_voc


def legacy(root):
    reg=portable_voc.verify_inputs(portable_voc.CROSS,portable_voc.hash_file(portable_voc.CROSS))
    ro=portable_voc.CROSS.with_name("cohort485.jsonl")
    bank={r["id"]:r for r in map(json.loads,ro.read_text().splitlines())}
    assert set(reg["ids"])==set(bank)
    sources,_=prepare(root)
    targets={q["id"]:SOURCE.overlap.trigrams(stem(q["question"])) for batches in sources.values() for rows in batches.values() for q,_,_ in rows}
    assert len(targets)==94
    remove=set();maximum=0.
    for k,q in bank.items():
        grams=SOURCE.overlap.trigrams(stem(q["question"]))
        score=max((len(grams&t)/max(1,len(grams|t)) for t in targets.values()),default=0.)
        maximum=max(maximum,score)
        if k in targets or score>=.85:remove.add(k)
    parent=root/"mmlupro-first-pass-blind-485-development"/"AUDIT.json";a=read(parent)
    baseline=root/"AUDIT_BY_SEED.json";hashes={Path(k).name:(k,h) for k,h in read(baseline)["batch_sha256"].items()}
    assert set(a["batches"])==set(hashes)
    tokenizer=Tokenizer.from_file(str(portable_voc.MODEL.with_name("tokenizer.json")))
    rows=[];seen=set()
    for name,digest in a["batches"].items():
        b=checked_batch(root/digest["path"],digest["sha256"])
        path,h=hashes[name];c=checked_batch(root/path,h)
        assert (b["seed"],b["ids"])==(c["seed"],c["ids"])
        for k,item,control in zip(b["ids"],b["rows"],c["arms"]["original70"]["rows"],strict=True):
            assert control["problem_id"]==k and control["seed"]==b["seed"] and (k,b["seed"]) not in seen
            seen.add((k,b["seed"]))
            if k in remove:continue
            q=bank[k];hit,gen,sub,value=cost(item,112,q,tokenizer)
            raw=item["draw"];track=item["profiles"]["112"];ids=raw["token_ids"][:112]
            record=dict(draft_ids=ids,draft=tokenizer.decode(ids,skip_special_tokens=True),prompt_tokens=item["prompt_tokens"],
                        readout=track.get("readout"),finish=raw["finish_reason"] if len(raw["token_ids"])<=112 else "length",value=value)
            x=observe(q["question"],record)
            x[3]=len(ids)/112 # Same definition as the 96-token target: fraction of first-draft cap.
            rows.append(dict(id=k,seed=b["seed"],x=x,y=[hit,int(control["correct"])-hit,control["output_tokens"]/1024.]))
    assert len(seen)==970 and len(rows)==2*(485-len(remove))
    return rows,dict(archive=portable_voc.hash_file(parent),control=portable_voc.hash_file(baseline),roster=portable_voc.hash_file(ro),
                     target_count=len(targets),excluded=sorted(remove),maximum_stem_jaccard=maximum)


def aux(rows):
    x=np.stack([r["x"] for r in rows]);y=np.stack([r["y"] for r in rows])
    return ExtraTreesRegressor(n_estimators=96,min_samples_leaf=12,max_depth=6,random_state=7312,n_jobs=1).fit(x,y)


def quality(y,p):
    b=y[:,0];g=y[:,1];discord=g!=0
    def auc(labels,scores):
        return float(roc_auc_score(labels,scores)) if len(set(labels))==2 else None
    return dict(n=len(b),first_accuracy=float(b.mean()),risk_brier=float(np.mean((b-p[:,0])**2)),
        first_correct_auc=auc(b,p[:,0]),discordant=int(discord.sum()),restart_gain_auc=auc(g[discord]>0,p[discord,1]),
        control_gen_forecast_wape_pct=float(100*np.abs(y[:,2]-p[:,2]).sum()/y[:,2].sum()))


def run(root):
    portable_voc.bridge()
    history,binding=legacy(root);panels=data(root)
    ids=np.array(sorted({r["id"] for r in history}));groups=dict(zip(ids,folds(ids,5,"legacy-risk"),strict=True))
    ix=np.arange(len(history));membership=np.array([groups[r["id"]] for r in history])
    x=np.stack([r["x"] for r in history]);y=np.stack([r["y"] for r in history]);oof=np.empty_like(y)
    for k in range(5):
        train=ix[membership!=k];test=ix[membership==k]
        oof[test]=aux([history[i] for i in train]).predict(x[test])
    model=aux(history);diagnostics={"legacy_question_oof":quality(y,oof)}
    expanded={}
    for group,rows in panels.items():
        z=model.predict(np.stack([r["x"] for r in rows]))
        truth=np.array([[r["v"][0,0],r["control"][0]-r["v"][0,0],r["control"][1]/1024.] for r in rows])
        diagnostics[group]=quality(truth,z)
        expanded[group]=[dict(r,x=np.r_[r["x"],extra]) for r,extra in zip(rows,z,strict=True)]
    results={}
    for held in panels:
        others=[s for s in panels if s!=held];trials=[]
        for label,cohorts in (("original",panels),("with_legacy",expanded)):
            a,b=[cohorts[g] for g in others];cross=[predict(a,fit(b)),predict(b,fit(a))]
            for price in (0.,.0625,.125,.25,.5,1.,2.,4.,8.,16.):
                reports=[evaluate(rows,pred,price)[0] for rows,pred in zip((a,b),cross,strict=True)]
                ss=[r for d in reports for r in d.values()]
                rank=[-max(max(0,2*r["generated"]/r["control_generated"]-1.) for r in ss),
                      min((r["correct"]-r["control_correct"])/r["n"] for r in ss),
                      sum(r["correct"] for r in ss),-sum(r["total"] for r in ss)]
                trials.append(dict(mode=label,price=price,rank=rank))
        output={}
        for label,subset in (("selected",trials),("auxiliary_only",[t for t in trials if t["mode"]=="with_legacy"])):
            t=max(subset,key=lambda v:v["rank"]);cohorts=expanded if t["mode"]=="with_legacy" else panels
            train=cohorts[others[0]]+cohorts[others[1]];heldrows=cohorts[held]
            assert {r["id"] for r in train}.isdisjoint(r["id"] for r in heldrows)
            scores,choices=evaluate(heldrows,predict(heldrows,fit(train)),t["price"])
            output[label]=dict(configuration=t,by_panel=scores,decisions=choices)
        results[held]=output
    dst=root/"first-short-repair-development/LEGACY_RISK_TRANSFER.json"
    atomic(dst,dict(independent=False,legacy=binding,groups=results,quality=diagnostics,training_states=len(history),
        runner=portable_voc.hash_file(Path(__file__)),target=portable_voc.hash_file(dst.with_name("AUDIT.json")),
        scope="Historical MMLU-Pro greedy 112-token drafts at temperature 0 are auxiliary supervision, distinct from target 96-token drafts at 0.6. Exact stored 112-token grading and charge checked. Question folds for historical prediction diagnostics. Entire development groups held out for routing. No new model calls or access to official holdout. Cost forecasts cover Original70, not the full deployed policy, and routing is an archived replay."))
    print(diagnostics)
    for h,g in results.items():print(h,g["selected"]["configuration"],[(s,r["correct"],r["generated"]) for s,r in g["selected"]["by_panel"].items()])


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
