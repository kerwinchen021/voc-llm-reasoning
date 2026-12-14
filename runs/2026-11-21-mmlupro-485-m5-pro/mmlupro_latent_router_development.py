"""Test whether the frozen model's question representation predicts the value of more compute."""

from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.linalg import solve

from mathbench_route_development import metrics
from mmlupro_full_group_gate import physical_pairs
from mmlupro_route_confirmation import REG, SEEDS
import portable_voc


REGULARIZATION = (.1, .5, 2., 8.)
PRICE = (0., .000025, .00005, .0001, .00015, .00025, .0004, .00065, .001, .0025, None)


def collect(records, backend, out):
    import mlx.core as mx
    from stochastic_voc.budget_online import utc
    from stochastic_voc.mmlupro_numeric_control_online import atomic

    clock = perf_counter()
    prompts = [backend.prepare(r["question"]) for r in records]
    endpoints, means = [], []
    for i in range(0,len(prompts),8):
        group=prompts[i:i+8]
        lengths=[len(p) for p in group]
        width=max(lengths)
        assert width<backend.context_limit
        ids=mx.array([p+[0]*(width-len(p)) for p in group])
        hidden=backend.model.model(ids).astype(mx.float32)
        visible=mx.arange(width)[None,:]<mx.array(lengths)[:,None]
        mean=(hidden*visible[:,:,None]).sum(axis=1)/mx.array(lengths)[:,None]
        last=hidden[mx.arange(len(group)),mx.array(lengths)-1]
        endpoints.append(np.asarray(last))
        means.append(np.asarray(mean))
        atomic(out/"capture_status.json",dict(questions=min(i+8,len(prompts)),updated=utc()))
    edge,center=np.concatenate(endpoints),np.concatenate(means)
    assert edge.shape==center.shape and edge.shape[0]==len(records)
    vectors=out/"embeddings.npz"
    np.savez_compressed(vectors,endpoint=edge,mean=center)
    return edge,center,sum(map(len,prompts)),perf_counter()-clock


def crossfit(embeddings, hits, generated, folds):
    target=np.column_stack(((hits[:,:,0]-hits[:,:,1]).mean(axis=1),
                            (generated[:,:,0]-generated[:,:,1]).mean(axis=1)))
    kernels={}
    for name, values in zip(("last_token","mean_prompt"),embeddings,strict=True):
        unit=values/np.linalg.norm(values,axis=1)[:,None]
        kernels[name]=np.asarray(unit@unit.T,dtype=np.float64)
    kernels["both"]=.5*(kernels["last_token"]+kernels["mean_prompt"])
    identities=np.arange(len(folds))
    rules=[(f,l,p) for f in kernels for l in REGULARIZATION for p in PRICE]
    selected={}
    final=np.zeros(len(folds),dtype=bool)
    diagnostic={spec:np.zeros(len(folds),dtype=bool) for spec in rules}

    def prediction(name, regularization, train, test):
        k=kernels[name]
        mean=target[train].mean(axis=0)
        weights=solve(k[np.ix_(train,train)]+regularization*np.eye(len(train)),
                      target[train]-mean,assume_a="pos")
        return k[np.ix_(test,train)]@weights+mean

    def gate(pred, price):
        return pred[:,0]>price*np.maximum(pred[:,1],100.) if price is not None else np.zeros(len(pred),dtype=bool)

    def score(chosen, index):
        return metrics(np.repeat(chosen[:,None],len(SEEDS),axis=1),hits[index],generated[index],SEEDS,False)

    for f in range(5):
        keep=identities[folds!=f]
        test=identities[folds==f]
        candidates=[]
        for name in kernels:
            for regularization in REGULARIZATION:
                inner=np.zeros((len(keep),2))
                for g in range(5):
                    if g==f:
                        continue
                    use=folds[keep]==g
                    inner[use]=prediction(name,regularization,keep[~use],keep[use])
                outer=prediction(name,regularization,keep,test)
                for price in PRICE:
                    rule=(name,regularization,price)
                    diagnostic[rule][test]=gate(outer,price)
                    check=score(gate(inner,price),keep)
                    saving=min(check["generated_saving_pct"].values())
                    if saving>=50:
                        choices=[min(check["delta_pp"].values()),saving,rule]
                        candidates.append(choices)
        if candidates:
            _,_,rule=max(candidates,key=lambda x:(x[0],x[1]))
            selected[f]=rule
            final[test]=diagnostic[rule][test]
        else:
            selected[f]=None
    return {
        "frozen_outer_folds":selected,"nested":score(final,identities),
        "descriptive":{str(rule):score(chosen,identities) for rule,chosen in diagnostic.items()},
    }


def run(root, mode):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.budget_online import utc
    from stochastic_voc.mmlupro_numeric_control_online import atomic, read

    reference=root/"mmlupro-477-route-confirmation"
    if mode=="preference":
        source=root/"mmlupro-short-finalizer-preference-development"/"full_development"
        out=root/"mmlupro-preference-latent-router-development"
    elif mode=="v60":
        source=root/"mmlupro-477-full-batch-development"
        out=root/"mmlupro-latent-router-development"
    else:
        raise ValueError(f"Unknown comparison: {mode}")
    records,hits,generated=physical_pairs(reference,source)
    control=read(reference/"AUDIT.json")
    assignment={}
    for name,digest in control["verified_batches"].items():
        path=reference/"batches"/name
        assert portable_voc.hash_file(path)==digest
        batch=read(path)
        group=name.split("-",1)[0]
        f=sha256(("latent-router-v1|"+group).encode()).digest()[0]%5
        for q in batch["ids"]:
            assert q not in assignment or assignment[q]==f
            assignment[q]=f
    fold=np.array([assignment[r["id"]] for r in records])
    assert set(fold)==set(range(5))
    lock=portable_voc.hash_file(REG)
    plan=portable_voc.verify_inputs(REG,lock)
    out.mkdir(exist_ok=True)
    model,_,_=v60.gate.backend_for(REG,plan)
    endpoints,means,tokens,seconds=collect(records,model,out)
    result=crossfit((endpoints,means),hits,generated,fold)
    result.update(registered_model=portable_voc.MODEL_SHA,registration=lock,
                  source_sha256=portable_voc.hash_file(source/"AUDIT.json"),
                  control_sha256=portable_voc.hash_file(reference/"AUDIT.json"),
                  runner_sha256=portable_voc.hash_file(Path(__file__)),finished=utc(),
                  embeddings_sha256=portable_voc.hash_file(out/"embeddings.npz"),
                  representation_tokens=tokens,representation_seconds=seconds,
                  scope="Nested batch-grouped development on the exposed 477 questions. The router observes "
                        "the frozen model's question-only final-layer activations. Generated cost replays "
                        "actual full-group branch ledgers. The representation forward pass submits additional "
                        "inputs and generates no text. No reserved questions or deployment timing.")
    atomic(out/"AUDIT.json",result)
    print(json.dumps({k:result[k] for k in ("nested","frozen_outer_folds","representation_tokens","representation_seconds")},indent=2))


if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2] if len(sys.argv)>2 else "v60")
