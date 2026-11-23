"""Reconstruct all five original Q heads and test their decision information on 256 source questions."""
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np
import freeze_abstention_budget as train
from audit_archived_prefix_allocation import train_score
from collect_sciq_word_reviews import register
from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from stochastic_voc.adapter import FrozenQAdapter
from stochastic_voc import mathqa_validation_extension_online as legacy
from voc_controller.state import ACTIONS,State,eligible,features


def run(root):
    out=root/train.ROOT/train.REL/"common-menu/program-check/prospective-budget32/archive896/paired-training256"
    src=read(out/"SOURCE_GATE.json");protocol=read(out/"REGISTRATION.json");ids=protocol["training"];n=len(ids);index={k:i for i,k in enumerate(ids)}
    seeds=protocol["seeds"];q=FrozenQAdapter("research/stochastic_voc/budget-online-v1/checkpoints/original70.json",
        expected_sha256="5497fb1bdf98d9e0ddae4dce72768b56462b6892344aab084ec60e2d6e672baa")
    seal=register(out/"HEADS_REGISTRATION.json",dict(source=hash_file(out/"SOURCE_GATE.json"),code=hash_file(Path(__file__)),q=q.sha256,
        scope="Same 256 paired training questions, folds, cost rule, labels and five bootstrap ridge settings as SOURCE_GATE. Add observable four-action feasibility masks, original Q means, paired action-minus-STOP across-head spread, per-head votes and all five action-minus-STOP predictions. Confirm mean action equals archived choice. Diagnostic; no transfer or independent items. Also count unanimous vs divided votes and benefit of physical same-state continuation in each."))
    raw={};unanimous=np.zeros((2,n),bool)
    ver=q.artifact["collection_manifest"].get("verification_protocol",1)
    for name,h in read(legacy.OUTPUT/"AUDIT.json")["batch_hashes"].items():
        path=Path(name);assert hash_file(path)==h;d=read(path);s=seeds.index(d["seed"])
        for k,c,o in zip(d["ids"],d["arms"]["candidate"]["rows"],d["arms"]["original70"]["rows"],strict=True):
            if k not in index:continue
            r=o if c["route"] in ("projected","two_projected") else c
            state=State.from_dict(r["original_state"]);allowed=eligible(state,512,4096)
            action,means,_,_=q.predict(state,allowed)
            assert action==r["raw"]["action"]
            z=q.model.vector(features(state,ver));heads=q.artifact["members"]
            assert len(heads)==5
            values={a:np.array([np.dot(z,m[a]) for m in heads]) for a in allowed}
            assert all(np.isclose(values[a].mean(),means[a]) for a in allowed)
            votes=[max(allowed,key=lambda a:values[a][j]) for j in range(5)]
            vec=[]
            for act in ACTIONS:
                if act in allowed:
                    diff=values[act]-values["STOP"];vec.extend([1,means[act],np.std(diff),votes.count(act)/5,*diff])
                else:vec.extend([0.]*9)
            i=index[k];raw[s,i]=vec;unanimous[s,i]=len(set(votes))==1
    assert len(raw)==2*n
    x=[[],[]];a=np.zeros((2,n,3),int);b=a.copy();o=a.copy()
    audit=read(out/"AUDIT.json")
    for s,seed in enumerate(seeds):
        for off in range(0,n,8):
            f=out/f"{off//8:02d}-{seed}.json";assert hash_file(f)==audit["receipts"][f.name]
            batch=read(f)
            for i,k in enumerate(ids[off:off+8],off):
                r=batch["rows"][k];z=r["readout"];score=np.sort(z["scores"]);p=np.exp(score-score[-1]);p/=sum(p)
                x[s].append([*r["phase"],score[-1],score[-1]-score[-2],score[-1]-score[0],-(p*np.log(p+1e-12)).sum(),z["submitted"]/1024,*raw[s,i]])
                a[s,i]=r["stop"];b[s,i]=r["continue"];o[s,i]=r["original"]
    x=np.array(x);y=np.stack([b[:,:,0]-a[:,:,0],(b[:,:,1]-a[:,:,1])/1024],axis=-1);actual=a.copy()
    order=sorted(range(n),key=lambda i:sha256(("literal-source-fold/"+ids[i]).encode()).digest());fold=np.empty(n,int);fold[order]=np.arange(n)%5
    for f in range(5):
        tr=fold!=f;te=~tr
        model=train_score(x[:,tr].reshape(-1,x.shape[-1]),y[:,tr].reshape(-1,2),np.tile(np.flatnonzero(tr),2))
        pred=model(x.reshape(-1,x.shape[-1])).reshape(2,n,2)
        priority=pred[:,:,0]/np.maximum(.02,pred[:,:,1]);best=None
        for cut in np.r_[np.inf,np.unique(priority[:,tr])[::-1]]:
            buy=priority>=cut;cost=np.where(buy[:,:,None],b,a)[:,tr].sum(axis=1);base=o[:,tr].sum(axis=1)
            excess=max(0,(cost[:,1]/(.48*base[:,1])).max()-1,(cost[:,2]/base[:,2]).max()-1)
            key=(excess,-min(cost[:,0]-base[:,0]),-sum(cost[:,0]),int(buy[:,tr].sum()))
            if best is None or key<best[0]:best=(key,buy)
        buy=best[1]&te;actual[buy]=b[buy]
    obs={}
    for s,seed in enumerate(seeds):
        obs[str(seed)]={}
        for tag,mask in (("unanimous",unanimous[s]),("divided",~unanimous[s])):
            delta=b[s,mask,0]-a[s,mask,0]
            obs[str(seed)][tag]=dict(n=int(mask.sum()),wins=int((delta>0).sum()),losses=int((delta<0).sum()))
    report=dict(registration=seal,source_gate=src["actions"]["learned"],augmented=actual.sum(axis=1).tolist(),reference=src["reference"],
        checked_states=len(raw),votes=obs,independent=False)
    atomic(out/"HEADS.json",report);print(report)


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
