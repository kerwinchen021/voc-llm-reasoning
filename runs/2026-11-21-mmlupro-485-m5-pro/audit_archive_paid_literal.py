"""Pay the queried numeric read even when continuing; distinguish same-state continuation from restart."""
import json
from pathlib import Path
import sys
import numpy as np
from transformers import AutoTokenizer
from audit_archived_prefix_allocation import groups,train_score
import audit_archived_math_concordance as previous
import freeze_abstention_budget as train
from audit_range_fallback import solve
from collect_sciq_word_reviews import register
from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
from portable_voc import MODEL,hash_file
from stochastic_voc import mathqa_validation_extension_online as legacy
from stochastic_voc.mathqa_original_phase_cost_analysis import feature_layout
from voc_baseline.data import Problem


def run(root):
    parent=root/train.ROOT/train.REL/"common-menu/program-check/prospective-budget32/archive896/draft64"
    src=parent/"literal";log=read(src/"AUDIT.json")
    seal=register(src/"PAID_REGISTRATION.json",dict(literal=hash_file(src/"AUDIT.json"),runner=hash_file(Path(__file__)),
       scope="At the zero-equation checkpoint every state pays the five-candidate likelihood read, including states that go on. Reuse a native prefix only on exact prompt and generated IDs; charge full restart otherwise. Also compare the known legacy continuation from that exact native state. Oracle uses shared per-question switches. Test five group-held-out ridge ensembles using paid logits/margin and already-known Q action, training-only cut on buying continuations under 48% original generation and at most original total for both seeds. Remaining 590 excluded."))
    prot=read(parent/"REGISTRATION.json");ids=prot["ids"];seeds=prot["seeds"];n=len(ids)
    rows={q["id"]:q for q in map(json.loads,(legacy.ROOT/"cohort896.jsonl").read_text().splitlines())}
    group,fold=groups(ids,rows);tok=AutoTokenizer.from_pretrained(str(MODEL.parent),local_files_only=True)
    records={}
    for nm,h in read(legacy.OUTPUT/"AUDIT.json")["batch_hashes"].items():
        path=Path(nm);assert hash_file(path)==h
        d=read(path)
        for k,c,o in zip(d["ids"],d["arms"]["candidate"]["rows"],d["arms"]["original70"]["rows"],strict=True):
            if k in ids:records[k,d["seed"]]=(o if c["route"] in ("projected","two_projected") else c,o)
    stop=np.zeros((2,n,3),int);ref=stop.copy();restart=stop.copy();cont=stop.copy()
    xs={};different=[0,0]
    for j,s in enumerate(seeds):
        for off in range(0,n,8):
            f=src/f"{off//8}-{s}.json";assert hash_file(f)==log["receipts"][f.name]
            d=read(f)["rows"]["0"]
            for i,k in enumerate(ids[off:off+8],off):
                r,o=records[k,s];q=rows[k];p=Problem(k,q["question"],q["answer"],q["grader"])
                st=r["original_state"];z=d[k];probe=z["readout"];opt=p.question.rsplit(" Answer choices are ",1)[1].removesuffix(". Give the numerical value.").split(", ")
                value=opt[probe["choice"]];ans=r"\boxed{"+value+"}"
                stop[j,i]=[legacy.prior.short.score(p,ans),z["generated"],z["total"]]
                sunk=np.array([0,probe["generated"],probe["generated"]+probe["submitted"]])
                def bill(row):
                    hit,g=legacy.regrade(row,p);return np.array([hit,g,g+previous.submitted.inputs(row,p.question,tok)[1]])
                ref[j,i]=bill(o);cont[j,i]=bill(r)+sunk
                same=all(st[key]==o["original_state"][key] for key in ("prompt","reasoning"))
                different[j]+=int(not same)
                restart[j,i]=ref[j,i]+(sunk if same else [0,z["generated"],z["total"]])
                scores=np.sort(probe["scores"]);sft=np.exp(scores-scores[-1]);sft/=sft.sum()
                xs[j,i]=[*feature_layout(p,r)[3],scores[-1],scores[-1]-scores[-2],scores[-1]-scores[0],
                         -(sft*np.log(sft+1e-12)).sum(),len(value),probe["submitted"]/1024]
    assert stop.sum(axis=1).tolist()==log["by_cap"]["0"]["totals"]
    x=np.array([[xs[j,i] for i in range(n)] for j in range(2)])
    baseline=ref.sum(axis=1);result={}
    for label,full in (("continue_archived_same_state",cont),("original_reuse_or_restart",restart)):
        oracle=solve(stop,full,baseline,baseline[:,0]+1)
        actual=stop.copy();counts={}
        for f in range(5):
            tr=fold!=f;te=~tr
            y=np.stack([full[:,:,0]-stop[:,:,0],(full[:,:,1]-stop[:,:,1])/1024],axis=-1)
            pred=train_score(x[:,tr].reshape(-1,x.shape[-1]),y[:,tr].reshape(-1,2),np.tile(group[tr],2))(x.reshape(-1,x.shape[-1])).reshape(2,n,2)
            ratio=pred[:,:,0]/np.maximum(.02,pred[:,:,1])
            candidates=np.r_[np.inf,np.unique(ratio[:,tr])[::-1]]
            best=None
            for cut in candidates:
                buy=ratio>=cut;cost=np.where(buy[:,:,None],full,stop)[:,tr].sum(axis=1)
                base=ref[:,tr].sum(axis=1)
                violation=max(0,(cost[:,1]/(.48*base[:,1])).max()-1,(cost[:,2]/base[:,2]).max()-1)
                rank=(violation,-min(cost[:,0]-base[:,0]),-sum(cost[:,0]),int(buy[:,tr].sum()))
                if best is None or rank<best[0]:best=(rank,buy)
            picked=best[1]&te;actual[picked]=full[picked];counts[str(f)]=picked.sum(axis=1).tolist()
        result[label]=dict(oracle=oracle,cv=actual.sum(axis=1).tolist(),fold_purchases=counts)
    atomic(src/"PAID.json",dict(registration=seal,seeds=seeds,reference=baseline.tolist(),different_prefix=different,
        results=result,independent=False))
    print(result,different)


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
