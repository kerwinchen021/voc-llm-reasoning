"""Compare frozen-Q action execution and fused numeric readout at the very same checkpoint."""
from collections import Counter,defaultdict
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from combine_native_rotation_evidence import evidence
from fit_matched_native_rotation import bias_for
from learn_native_entry_disputes import learn,pair
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import options
from mmlupro_torch_paired_development import inputs
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
import portable_voc
from probe_prompt_option_margin import PANELS
from run_native_entry_dispute_smoke import decide
from voc_baseline.grading import grade_answer
from voc_controller.state import State,eligible

ACTIONS=("STOP","CONTINUE","VERIFY","RESTART")


def gather(root):
    portable_voc.bridge()
    qm,_,_,_,binding=inputs(root,portable_voc.MODEL.parent)
    f=root/"short-option-rotation-development";model=read(f/"live-smoke/MODEL.json")
    assert qm.sha256==read(f/"live-smoke/REGISTRATION.json")["q"]
    fitted=set(model["training_ids"]);entries={};layers={};sourcebase={}
    ea=read(f/"ENTRY_GATE.json");comp=read(f/"mmlu-transfer/AUDIT.json")
    for n,h in ea["training_receipts"].items():entries.update(checked_batch(f/n,h)["rows"])
    for n,h in comp["receipts"].items():
        for r in checked_batch(f/"mmlu-transfer"/n,h)["rows"]:entries.setdefault(r["id"],r["entry"])
    for n,h in read(f/"MATCHED_NATIVE_TRANSFER.json")["receipts"].items():
        if n.startswith("source-"):
            for r in checked_batch(f/"matched-prefixes"/n,h)["rows"]:sourcebase[r["id"],r["seed"]]=r
    ld=root/"native-layer-readout-development";la=read(ld/"AUDIT.json")
    for pane,records in la["receipts"].items():
        for n,h in records.items():
            for r in checked_batch(ld/pane/n,h)["rows"]:layers[r["id"],r["seed"]]=r
    groups=defaultdict(list)
    def make(q,state,raw,c,entry,group):
        k,s=state.problem_id,state.prefix_seed;lr=layers[k,s];n=len(state.reasoning);p=len(state.prompt)
        assert lr["prefix_gen"]==n and lr["prefix_sub"]==p
        act,means,heads,_=qm.predict(state,eligible(state,512,4096));assert act==raw["action"]
        target=np.array([int(grade_answer(r"\boxed{"+v+"}",q["answer"],q["grader"]).correct) for v in options(q["question"])])
        hits=int(grade_answer((raw.get("answer") or {}).get("text",""),q["answer"],q["grader"]).correct)
        assert hits==raw["correct"] and raw["cost"]["complete"] and np.array_equal(lr["hits"],target)
        top=np.sort(lr["scores"]["28"]);i=int(np.argmax(lr["scores"]["28"]));ro=dict(scores=lr["scores"]["28"],margin=top[-1]-top[-2])
        numeric=dict(length=n,readout=ro,gen=n+lr["lengths"][i],sub=p+lr["submitted"])
        delta=np.array([means.get(a,means["STOP"])-means["STOP"] for a in ACTIONS])
        x=np.r_[n/256,p/512,means["STOP"],delta,[heads.get(a,{"std":0})["std"] for a in ACTIONS],[a==act for a in ACTIONS]]
        return dict(id=k,seed=s,group=group,target=target,draws=entry,numeric=numeric,original=int(c["correct"]),
                    cg=c["output_tokens"],ct=c["input_tokens_submitted"]+c["output_tokens"],state_x=x,action=act,
                    raw_hit=hits,raw_gen=raw["cost"]["generated_tokens"],raw_sub=raw["cost"]["input_tokens_submitted"],prefix=n,prompt=p)
    for panel,name in zip(("old","fresh"),PANELS,strict=True):
        d=root/name;qs={q["id"]:q for q in map(json.loads,(d/"cohort.jsonl").read_text().splitlines())}
        m=read(d/"metal/manifest.json")
        for n,h in m["receipts"].items():
            for c in checked_batch(d/"metal/batches"/n,h)["arms"]["original70"]["rows"]:
                k=c["problem_id"];g=("fit_" if k in fitted else "complement_")+panel
                r=make(qs[k],State.from_dict(c["original_state"]),c["raw"],c,entries[k],g)
                assert r["raw_hit"]==r["original"] and r["prefix"]+r["raw_gen"]==r["cg"]
                groups[g].append(r)
    d=root/"arc-author-train-numeric-development";ds=read(d/"AUDIT.json")["panels"]["ARC-Challenge"]
    qs={q["id"]:q for q in map(json.loads,(d/ds["file"]).read_text().splitlines())}
    ng=root/"arc-original-action-at-gate";na=read(ng/"AUDIT.json");cg=root/"arc-short-vote-development";ca=read(cg/"AUDIT.json")
    for rel,h in read(f/"live-complete/AUDIT.json")["receipts"].items():
        file=Path(rel).name;b=checked_batch(f/rel,h)
        alt=checked_batch(ng/"batches"/file,na["receipts"][file]);control=checked_batch(cg/"batches"/file,ca["receipts"][file])
        for r,a,c in zip(b["rows"],alt["rows"],control["arms"]["original70"]["rows"],strict=True):
            k=r["id"];assert k==a["id"]==c["problem_id"]
            groups["ARC"].append(make(qs[k],State.from_dict(r["native"]["state"]),a["raw"],c,r["entry"],"ARC"))
    for g,rows in groups.items():
        if g.startswith("fit_"):
            other=groups["fit_fresh" if g=="fit_old" else "fit_old"];bias=bias_for(other)
            src=[pair(dict(r,ro=sourcebase[r["id"],r["seed"]]["readout"],length=sourcebase[r["id"],r["seed"]]["length"]),bias,"native") for r in other]
            target=[pair(dict(r,ro=r["numeric"]["readout"],length=r["prefix"]),bias,"native") for r in rows]
            prob,_=learn(src,target)
            decisions=[(p["entry"] if p["entry"]!=p["first"] and pr>.5 else p["fused"],pr) for p,pr in zip(target,prob)]
        else:
            bias=np.array(model["position_bias"]);decisions=[decide(model,r["numeric"],r["draws"]) for r in rows]
        for r,(i,p) in zip(rows,decisions,strict=True):
            n=r["numeric"];entry_sub=sum(d["submitted"] for d in r["draws"][:2]);r["esub"]=entry_sub
            g=n["gen"]+2;r["cheap"]=np.array([r["target"][i],g,g+n["sub"]+entry_sub],int)
            ev=evidence(r["draws"][:2],bias);sv=np.sort(ev);x=r["state_x"]
            r["entry_x"]=np.r_[x,sv[-1]-sv[-2],r["draws"][0]["choice"]==r["draws"][1]["choice"]]
            pairx=pair(dict(r,ro=n["readout"],length=n["length"]),bias,"native")["x"]
            r["paid_x"]=np.r_[r["entry_x"],pairx,p]
    return groups


def menu(r,stage):
    g=r["prefix"]+r["raw_gen"];t=g+r["prompt"]+r["raw_sub"]
    if stage=="entry":g+=2;t+=2+r["esub"]
    if stage=="paid":
        g=r["cheap"][1]+r["raw_gen"];t=r["cheap"][2]+r["raw_sub"]+r["raw_gen"]
    return np.stack([r["cheap"],[r["raw_hit"],g,t]])


def forecast(source,test,stage):
    x=np.stack([r[stage+"_x"] for r in source]);z=np.stack([r[stage+"_x"] for r in test])
    v=np.stack([menu(r,stage) for r in source]);y=(v[:,1,:2]-v[:,0,:2]).astype(float);y[:,1]/=1024
    keys=[r["id"] for r in source];ids=np.unique(keys);preds=[]
    for j in range(5):
        ct=Counter(np.random.default_rng(7327+j).choice(ids,len(ids),replace=True));w=np.array([ct[k]/2 for k in keys])
        sc=StandardScaler().fit(x,sample_weight=w)
        m=Ridge(alpha=20.).fit(sc.transform(x),y,sample_weight=w);preds.append(m.predict(sc.transform(z)))
    return np.mean(preds,axis=0)


def assess(test,stage,pred,price):
    s=defaultdict(Counter);changes={}
    for r,(gain,cost) in zip(test,pred,strict=True):
        buy=int(gain>price*cost);v=menu(r,stage);h,g,t=map(int,v[buy])
        key=f'{r["group"]}/{r["seed"]}';s[key].update(n=1,correct=h,gen=g,total=t,raw=int(v[1,0]),cheap=int(v[0,0]),buy=buy,
            fix=int(h>v[0,0]),loss=int(h<v[0,0]),original=r["original"],original_gen=r["cg"],original_total=r["ct"])
        changes[f'{r["id"]}/{r["seed"]}']=buy
    return dict(stats=s,choices=changes)


def bounds(rows):
    result={}
    for seed in (103303,103307):
        sub=[r for r in rows if r["seed"]==seed];dp={0:0};actions=defaultdict(Counter)
        for r in sub:
            vs=menu(r,"state")
            nxt={}
            for h0,g0 in dp.items():
                for h,g,_ in vs:
                    h1=int(h0+h);nxt[h1]=min(nxt.get(h1,10**12),int(g0+g))
            dp=nxt
            h,gh,_=vs[0];q,gq,_=vs[1]
            actions[r["action"]].update(n=1,numeric=int(h),q=int(q),fix=int(q>h),loss=int(q<h),added_gen=int(gq-gh))
        target=sum(r["original"] for r in sub)+1;budget=sum(r["cg"] for r in sub)//2
        result[seed]=dict(half_gen=budget,required_correct=target,max_correct_under_budget=max((h for h,g in dp.items() if g<=budget),default=None),
            minimum_gen_to_target=min((g for h,g in dp.items() if h>=target),default=None),by_frozen_q_action=actions)
    return result


def run(root):
    groups=gather(root);a,b=groups["fit_old"],groups["fit_fresh"];train=a+b
    test=[r for k,rows in groups.items() if not k.startswith("fit_") for r in rows]
    assert {r["id"] for r in train}.isdisjoint(r["id"] for r in test)
    prices=(0.,.125,.25,.5,1.,2.,4.,8.);reports={}
    for stage in ("state","entry","paid"):
        cross=np.concatenate([forecast(b,a,stage),forecast(a,b,stage)]);trials={}
        for p in prices:
            ss=assess(train,stage,cross,p)["stats"].values()
            trials[p]=[-max(max(0,2*s["gen"]/s["original_gen"]-1) for s in ss),min((s["correct"]-s["original"])/s["n"] for s in ss),
                       sum(s["correct"] for s in ss),-sum(s["total"] for s in ss)]
        best=max(prices,key=trials.get);pred=forecast(train,test,stage)
        reports[stage]=dict(selected_price=best,source_trials=trials,
            selected=assess(test,stage,pred,best),fixed=assess(test,stage,pred,.5))
    out=root/"short-option-rotation-development/mmlu-transfer"
    atomic(out/"TERMINAL_ACTIONS.json",dict(independent=False,runner=hash_file(Path(__file__)),source=hash_file(out/"AUDIT.json"),reports=reports,
        menu_bounds={g:bounds(rs) for g,rs in groups.items()},wall_seconds=None,
        scope="Compare actual original frozen Q action to a numeric readout at the very same saved native state. MMLU uses the full original prefix; ARC uses its physical early native prefix and measured Q tail there. State gate observes only real native Q means, dispersions, action, length and prompt size. Entry gate adds two paid letter calls; paid gate adds whole numeric readout. Source terminal predictions on fitted questions use the other MMLU group's baseline head. Evaluations on 96 other MMLU and 23 ARC development questions; this routing and mixed batch runtime were not run live. Bounds see outcomes and are not validation."))
    for stage,v in reports.items():print(stage,v["selected_price"],[(k,s["correct"],s["gen"]) for k,s in v["selected"]["stats"].items()])


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
