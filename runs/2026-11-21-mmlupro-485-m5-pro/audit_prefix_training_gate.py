"""Source-only screen before evaluating the 128 reserved transfer questions."""
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np
from audit_archived_prefix_allocation import train_score
from audit_range_fallback import solve
import freeze_abstention_budget as train
from collect_sciq_word_reviews import register
from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file


def run(root):
    study=root/train.ROOT/train.REL/"common-menu/program-check/prospective-budget32/archive896/paired-training256"
    reg=read(study/"REGISTRATION.json");ids=reg["training"];n=len(ids)
    seal=register(study/"GATE_REGISTRATION.json",dict(code=hash_file(Path(__file__)),collection=hash_file(study/"REGISTRATION.json"),
        scope="Source-only five folds grouped by question, exactly one question per masked/trigram family. Train on both seeds of other folds, full paid continuation minus immediate exit hit and incremental cost. Set deployment threshold from other folds' realized costs and gains under 48% generation, at most 100% total of Original70. Compare learned gain per token, predicted cheapest continuation and equal purchase counts assigned by ID hash. Gate the 128 reserved new readouts on learned outer-fold totals exceeding original correct by at least one on each seed, at most half generated and no total increase. Oracle is a retrospective ceiling only."))
    if sys.argv[-1]=="--register":return
    authority=read(study/"AUDIT.json");seeds=reg["seeds"]
    arrays={arm:np.zeros((2,n,3),int) for arm in ("stop","continue","original")}
    data=[[],[]]
    for j,s in enumerate(seeds):
        for off in range(0,n,8):
            p=study/f"{off//8:02d}-{s}.json";assert hash_file(p)==authority["receipts"][p.name]
            rows=read(p)["rows"]
            for i,k in enumerate(ids[off:off+8],off):
                r=rows[k];z=r["readout"];score=np.sort(z["scores"]);pr=np.exp(score-score[-1]);pr/=sum(pr)
                data[j].append([*r["phase"],score[-1],score[-1]-score[-2],score[-1]-score[0],-(pr*np.log(pr+1e-12)).sum(),z["submitted"]/1024])
                for key,mat in arrays.items():mat[j,i]=r[key]
    x=np.array(data);a=arrays["stop"];b=arrays["continue"];o=arrays["original"];ref=o.sum(axis=1)
    y=np.stack([b[:,:,0]-a[:,:,0],(b[:,:,1]-a[:,:,1])/1024],axis=-1)
    order=sorted(range(n),key=lambda i:sha256(("literal-source-fold/"+ids[i]).encode()).digest())
    fold=np.empty(n,int);fold[order]=np.arange(n)%5
    actual={arm:a.copy() for arm in ("learned","cheapest","hash_quota")};detail={}
    forecast=np.zeros((2,n))
    for f in range(5):
        tr=fold!=f;te=~tr
        model=train_score(x[:,tr].reshape(-1,x.shape[-1]),y[:,tr].reshape(-1,2),np.tile(np.flatnonzero(tr),2))
        prediction=model(x.reshape(-1,x.shape[-1])).reshape(2,n,2)
        cost=np.maximum(.02,prediction[:,:,1]);forecast[:,te]=1024*cost[:,te]
        scores={"learned":prediction[:,:,0]/cost,"cheapest":-cost}
        detail[str(f)]={}
        for arm,priority in scores.items():
            best=None
            for cut in np.r_[np.inf,np.unique(priority[:,tr])[::-1]]:
                buy=priority>=cut;spend=np.where(buy[:,:,None],b,a)[:,tr].sum(axis=1);base=o[:,tr].sum(axis=1)
                excess=max(0,(spend[:,1]/(.48*base[:,1])).max()-1,(spend[:,2]/base[:,2]).max()-1)
                criterion=(excess,-min(spend[:,0]-base[:,0]),-sum(spend[:,0]),int(buy[:,tr].sum()))
                if best is None or criterion<best[0]:best=(criterion,buy)
            selected=best[1]&te;actual[arm][selected]=b[selected];counts=selected.sum(axis=1)
            detail[str(f)][arm]=counts.tolist()
            if arm=="learned":
                hashed=sorted(np.flatnonzero(te),key=lambda i:sha256(("prefix-hash-quota/"+ids[i]).encode()).digest())
                for j,count in enumerate(counts):actual["hash_quota"][j,hashed[:count]]=b[j,hashed[:count]]
    summary={arm:v.sum(axis=1).tolist() for arm,v in actual.items()}
    pred=actual["learned"].sum(axis=1)
    passed=bool(np.all(pred[:,0]>=ref[:,0]+1) and np.all(2*pred[:,1]<=ref[:,1]) and np.all(pred[:,2]<=ref[:,2]))
    oracle=solve(a,b,ref,ref[:,0]+1)
    sample=np.random.default_rng(103313).integers(n,size=(12000,n))
    ci=[]
    for j in range(2):
        ca=actual["learned"][j,sample].sum(axis=1);co=o[j,sample].sum(axis=1)
        ci.append(np.quantile(np.c_[100*(ca[:,0]-co[:,0])/n,100*(1-ca[:,1:]/co[:,1:])],[.025,.975],axis=0).T.tolist())
    true=b[:,:,1]-a[:,:,1]
    result=dict(registration=seal,receipts=hash_file(study/"AUDIT.json"),n=n,reference=ref.tolist(),actions=summary,
        fold_purchases=detail,paired95=ci,incremental_generation_wape=(100*abs(forecast-true).sum(axis=1)/abs(true).sum(axis=1)).tolist(),
        oracle=oracle,pass_source_gate=passed,independent=False)
    atomic(study/"SOURCE_GATE.json",result);print(result)


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
