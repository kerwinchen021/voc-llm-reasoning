"""Contrast equal-size extension supervision from MMLU and out-of-fold ARC examples."""
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

from audit_short_continuation_value import extension_prediction
from fit_phase2_repair_policy import partition
from fit_short_repair_value import fit,predict
from mmlupro_blind_option_vectors import atomic
from portable_voc import hash_file
from train_short_pairwise_ranking import assemble


def eligible_groups(rows):
    grouped=defaultdict(dict)
    for r in rows:
        if r["available"][3]:grouped[r["id"]][r["seed"]]=dict(r,can_extend=True)
    return grouped


def matched_training(candidates,patterns,salt):
    # Match every MMLU question's observed seed pattern with a distinct ARC
    # question. Extra available seeds of its ARC counterpart are not trained on.
    order=sorted(candidates,key=lambda q:sha256((salt+q).encode()).digest())
    slot={}
    def assign(i,seen):
        for q in order:
            if q in seen or not set(patterns[i]).issubset(candidates[q]):continue
            seen.add(q)
            if q not in slot or assign(slot[q],seen):
                slot[q]=i
                return True
        return False
    for i in range(len(patterns)):assert assign(i,set())
    return [candidates[q][seed] for q,i in slot.items() for seed in patterns[i]]


def choose(test,base,ext):
    pred=np.concatenate([base,ext[:,None,:]],axis=1)
    u=pred[:,:,0]-.5*np.maximum(0,pred[:,:,1])
    u=np.column_stack((np.zeros(len(test)),u))
    u[~np.stack([r["available"] for r in test])]=-np.inf
    return u.argmax(axis=1)


def run(root):
    pools=assemble(root);rows=pools["ARC"];mm=pools["old"]+pools["fresh"]
    groups=eligible_groups(mm);patterns=[sorted(s) for s in groups.values()]
    mtrain=[r for rs in groups.values() for r in rs.values()]
    assert len(patterns)==6 and len(mtrain)==8
    folds=partition(rows,5,"extension-source-matching")
    assert {r["id"] for r in mm}.isdisjoint(r["id"] for r in rows)
    first_heads=fit(mm);output=defaultdict(lambda:defaultdict(Counter));draws=[]
    for fold in range(5):
        test=[r for r,f in zip(rows,folds) if f==fold]
        candidates=eligible_groups([r for r,f in zip(rows,folds) if f!=fold])
        assert set(candidates).isdisjoint(r["id"] for r in test)
        base=predict(test,first_heads)
        baseline=choose(test,base,extension_prediction(mtrain,test))
        for rep in range(24):
            train=matched_training(candidates,patterns,f"matched-extension/{fold}/{rep}/")
            assert Counter(r["seed"] for r in train)==Counter(r["seed"] for r in mtrain)
            assert len({r["id"] for r in train})==len(groups)
            actions=choose(test,base,extension_prediction(train,test))
            draws.append(dict(fold=fold,rep=rep,train=[(r["id"],r["seed"]) for r in train],
                              test=[(r["id"],r["seed"],int(a),int(b)) for r,a,b in zip(test,baseline,actions,strict=True)]))
            for r,a,b in zip(test,baseline,actions,strict=True):
                s=output[f'{r["panel"]}/{r["seed"]}'][rep];s.update(n=1,switched=int(a!=b))
                for label,act in (("mmlu",a),("arc",b)):
                    h,g,t=map(int,r["menu"][act])
                    s.update({label+"_correct":h,label+"_gen":g,label+"_total":t,label+"_extend":int(act==3)})
    result={}
    for k,obs in output.items():
        assert len(obs)==24 and len({s["n"] for s in obs.values()})==1
        stats={field:float(np.mean([v[field] for v in obs.values()])) for field in obs[0]}
        diffs=[s["arc_correct"]-s["mmlu_correct"] for s in obs.values()]
        stats.update(repetition_delta_range=[min(diffs),max(diffs)],improves_in=sum(x>0 for x in diffs))
        result[k]=stats;print(k,stats["mmlu_correct"],stats["arc_correct"],stats["arc_gen"],stats["repetition_delta_range"])
    folder=root/"short-draft-continuation-development"
    atomic(folder/"MATCHED_EXTENSION_SOURCES.json",dict(independent=False,runner=hash_file(Path(__file__)),
           source=hash_file(folder/"ACTION_VALUE.json"),mmlu_training=[(r["id"],r["seed"]) for r in mtrain],
           source_seed_patterns=patterns,repetitions=24,by_panel=result,fold_draws=draws,
           scope="Keep three action heads trained on MMLU96, same five extension heads, price and utility. Compare six fixed MMLU extension questions to six available ARC-train questions, with identical eligibility seed patterns, selected without payoffs. Each ARC question with both seeds is held out of its own training fold. Pool available training across ARC-Challenge and Easy. Average 24 deterministic training subset selections. The range reflects variation across these selections only. These are 30 existing ARC development questions, not 720 questions or a new independent evaluation."))


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
