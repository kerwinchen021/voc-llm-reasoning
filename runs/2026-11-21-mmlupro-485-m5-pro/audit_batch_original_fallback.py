"""Test full-batch Original70 substitution with measured counterfactual bills."""
from pathlib import Path
import json
import sys
import numpy as np
from mmlupro_blind_option_vectors import atomic
from mmlupro_fresh_confirmation_audit import checked_receipt
from mmlupro_v60_submitted_audit import read
import portable_voc


def panel(root,name,new):
    src=root/name;out=src/"metal";m=read(out/"manifest.json")
    assert m["status"]=="complete" and len(m["receipts"])==24
    stats=[];features=[];ids_by_batch=[]
    for group in range(12):
        seeds=[]
        for ix,seed in enumerate((103303,103307)):
            f=f"{group:03d}-{seed}.json"
            block=checked_receipt(out/"batches"/f,m["receipts"][f])
            a=block["arms"];ctrl=a["original70"]
            base=a["direct_box_fallback"]["base"] if new else a["fusion112"]
            # These entry actions depend only on the question and the original frozen batch.
            routes=[r["entry_action"] for r in base["rows"]]
            if ix==0:
                features.append(sum(v.startswith("blind_") for v in routes));ids_by_batch.append(block["ids"])
            else:
                assert block["ids"]==ids_by_batch[-1] and features[-1]==sum(v.startswith("blind_") for v in routes)
            seeds.append([[sum(r["correct"] for r in arm["rows"]),arm["generated"],arm["submitted"],arm["seconds"]]
                          for arm in (base,ctrl)])
        stats.append(seeds)
    return np.array(stats),np.array(features),ids_by_batch,portable_voc.hash_file(out/"manifest.json")


def measure(data,pick):
    base=data[:,:,0,:];control=data[:,:,1,:]
    metric=np.where(pick[:,None,None],control,base).sum(axis=0);reference=control.sum(axis=0)
    gain=metric[:,0]-reference[:,0];saving=100*(1-metric[:,1]/reference[:,1])
    total=100*(1-metric[:,1:3].sum(axis=1)/reference[:,1:3].sum(axis=1))
    return dict(batches=np.flatnonzero(pick).tolist(),correct=metric[:,0].astype(int).tolist(),gain_correct=gain.astype(int).tolist(),
                generated_saving_pct=saving.tolist(),total_saving_pct=total.tolist(),
                summed_batch_seconds=metric[:,3].tolist(),passes=bool(np.all((gain>=1)&(saving>=50))))


def run(root):
    sources=[("prior","mmlu-author-dev-blind-fusion-replication",False),("fresh","mmlu-author-unused-direct-fallback",True)]
    panels={};summaries={}
    for name,folder,new in sources:
        data,blind,ids,seal=panel(root,folder,new);panels[name]=(data,blind,ids)
        masks=((np.arange(1<<len(ids))[:,None]>>np.arange(len(ids)))&1).astype(bool)
        reference=data[:,:,1,:].sum(axis=0)
        metrics=data[:,:,0,:].sum(axis=0)[None,:,:]+np.einsum("bg,gsk->bsk",masks.astype(float),data[:,:,1,:]-data[:,:,0,:])
        delta=metrics[:,:,0]-reference[None,:,0];slack=reference[None,:,1]-2*metrics[:,:,1]
        gate=(delta.min(axis=1)>=1)&(slack.min(axis=1)>=0);feasible=slack.min(axis=1)>=0
        summaries[name]=dict(source_sha256=seal,knife_edge_oracle_count=int(gate.sum()),subsets=len(masks),within_budget=int(feasible.sum()),
                best_possible_worst_seed_gain=int(delta[feasible].min(axis=1).max()),baseline=measure(data,masks[0]))
    transfers={}
    # Fit only the minimum number of blind entries at which a whole batch uses Original70.
    # Distinct from the oracle: the same scalar applies once per batch, for both seeds.
    for train,test in (("prior","fresh"),("fresh","prior")):
        x,b,_=panels[train];y,other,_=panels[test]
        candidates=[(threshold,measure(x,b>=threshold)) for threshold in range(10)]
        compatible=[(t,s) for t,s in candidates if min(s["generated_saving_pct"])>=50]
        t,fit=max(compatible,key=lambda pair:(min(pair[1]["gain_correct"]),min(pair[1]["generated_saving_pct"]),pair[0]))
        transfers[train+"_to_"+test]=dict(minimum_blind_entries=t,training=fit,test=measure(y,other>=t))
    result=dict(independent=False,by_panel=summaries,transfer=transfers,runner_sha256=portable_voc.hash_file(Path(__file__)),
        scope="Reuse the exact paid whole-batch outputs of the base fusion before direct fallback and Original70. Same batch selection across seeds. Clairvoyant subset counts bound feasibility, while the transferred threshold sees only pre-generation entries. Summed measured branch times are replay estimates, not a fresh end-to-end run.")
    atomic(root/"mmlu-author-unused-direct-fallback"/"metal"/"BATCH_ROUTE_DIAGNOSIS.json",result)
    print([(k,v["knife_edge_oracle_count"],v["within_budget"],v["best_possible_worst_seed_gain"]) for k,v in summaries.items()])
    print([(k,v["minimum_blind_entries"],v["test"]["correct"],v["test"]["generated_saving_pct"]) for k,v in transfers.items()])


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
