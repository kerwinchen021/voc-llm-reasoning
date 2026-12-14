"""Decompose native repair/restart gains while preserving the original transition costs."""
from pathlib import Path
import sys

import numpy as np

from audit_short_continuation_value import extension_prediction
from decompose_continuation_gain import chance,conditionals,gain
from fit_short_repair_value import fit,predict
from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from train_short_pairwise_ranking import assemble,measure
from transfer_legacy_continuation import metrics


def arm_gain(rows,test,act):
    source=[r for r in rows if r["available"][act]]
    x=np.stack([r["x"] for r in source]);z=np.stack([r["x"] for r in test])
    h=np.array([r["menu"][0,0] for r in source]);y=np.stack([r["menu"][act,:2]-r["menu"][0,:2] for r in source])
    fix,spoil=conditionals(x,y,h,z)
    return gain(chance(x,h,z),fix,spoil)


def run(root):
    groups=assemble(root);result={}
    for target,rows in groups.items():
        train=[r for k,rs in groups.items() if target!=k for r in rs]
        test=[r for r in rows if r["paired"]]
        assert {r["id"] for r in train}.isdisjoint(r["id"] for r in test)
        extra=[dict(r,can_extend=bool(r["available"][3])) for r in train if r["paired"]]
        base=np.concatenate([predict(test,fit(train)),extension_prediction(extra,test)[:,None,:]],axis=1)
        transition=[arm_gain(train,test,a) for a in (1,2)]
        out={}
        for variant,replace in (("original",()),("repair_only",(1,)),("restart_only",(2,)),("both",(1,2))):
            pred=base.copy()
            for act in replace:pred[:,act-1,0]=transition[act-1]
            u=np.column_stack([np.zeros(len(test)),pred[:,:,0]-.5*np.maximum(0,pred[:,:,1])])
            u[~np.stack([r["available"] for r in test])]=-np.inf
            actions=u.argmax(axis=1);quality={}
            for act in (1,2):
                mask=np.array([r["available"][act] for r in test])
                y=np.stack([r["menu"][act,:2]-r["menu"][0,:2] for r in test]).astype(float);y[:,1]/=1024.
                quality[str(act)]=metrics(y[mask],pred[mask,act-1])
            out[variant]=dict(stats=measure(test,actions),quality=quality,
                            choices={f'{r["id"]}/{r["seed"]}':int(a) for r,a in zip(test,actions,strict=True)})
        result[target]=out
    dest=root/"short-draft-continuation-development"
    ref=read(dest/"ACTION_VALUE.json")["measured_extension"]
    for group in result.values():
        for k,s in group["original"]["stats"].items():
            assert [s[j] for j in ("correct","gen","total")]==[ref[k]["rule"]["new_"+j] for j in ("correct","gen","total")]
    atomic(dest/"NATIVE_TRANSITION_GAINS.json",dict(independent=False,runner=hash_file(Path(__file__)),parent=hash_file(dest/"ACTION_VALUE.json"),
           method=hash_file(dest/"CONDITIONAL_CONTINUATION_GAIN.json"),groups=result,
           scope="Four-action source-held-out replay at price 0.5 on 46 previously exposed pilot questions. Fit the probability of fixing a wrong answer and spoiling a correct answer only in eligible training states. At inference predict initial correctness; never condition on the actual answer. Change repair and restart gain forecasts singly and jointly. Original three-arm cost heads and continuation estimate fixed. Both seeds of all test questions outside training."))
    for k,o in result["ARC"].items():print(k,[(s,r["correct"],r["gen"]) for s,r in o["stats"].items()])


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
