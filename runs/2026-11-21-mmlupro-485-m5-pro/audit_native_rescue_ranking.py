"""Check the entire nonnegative purchase-price frontier and per-action gain rankings."""
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

from fit_post_native_rescue import predict
from learn_post_native_adoption import adoption,adjusted,dataset,measure,train_purchase
from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file


def prices(pred):
    gains=np.column_stack([np.zeros(len(pred)),pred[:,:,0]])
    costs=np.column_stack([np.zeros(len(pred)),pred[:,:,1]])
    cuts={0.}
    for a,b in ((0,1),(0,2),(1,2)):
        dx=costs[:,a]-costs[:,b];valid=dx!=0
        p=(gains[:,a]-gains[:,b])[valid]/dx[valid]
        cuts.update(map(float,p[p>=0]))
    points=sorted(cuts)
    return sorted(cuts|{(a+b)/2 for a,b in zip(points,points[1:])}|{points[-1]+max(1.,points[-1])})


def audit(test,pred,adopt):
    kept=adjusted(test,adopt);candidates={};seen=set();best=None
    for price in prices(pred):
        u=pred[:,:,0]-price*pred[:,:,1]
        actions=np.column_stack([np.zeros(len(test)),u]).argmax(axis=1)
        if actions.tobytes() in seen:continue
        seen.add(actions.tobytes());s=measure(test,actions,adopt)["stats"]
        if any(2*r["gen"]>r["original_gen"] for r in s.values()):continue
        rank=(min(r["correct"]-r["original"] for r in s.values()),sum(r["correct"] for r in s.values()),-sum(r["gen"] for r in s.values()))
        if best is None or rank>best[0]:best=(rank,dict(price=price,stats=s))
        for k,r in s.items():
            candidates[k]=max(candidates.get(k,-1),r["correct"])
    diagnostics={}
    for a in (1,2):
        for s in (103303,103307):
            ix=[j for j,r in enumerate(test) if r["seed"]==s]
            actual=np.array([int(kept[j]["v"][a,0]-kept[j]["v"][0,0]) for j in ix]);p=pred[ix,a-1,0]
            ranking=np.argsort(-p,kind="stable")
            diagnostics[f"{a}/{s}"]=dict(fixable=int((actual>0).sum()),spoils=int((actual<0).sum()),
                predicted_net_gain=float(p.sum()),actual_net_gain=int(actual.sum()),
                fix_ranks=[i+1 for i,k in enumerate(ranking) if actual[k]>0],
                fix_auc=float(roc_auc_score(actual>0,p)) if len(set(actual>0))==2 else None)
    return dict(unique_choices=len(seen),best_budget_feasible=best[1] if best else None,
                separate_best=candidates,gain_diagnostics=diagnostics)


def run(root):
    a=dataset(root);train=a["old"]+a["fresh"];test=a["ARC"]
    retained=adoption(train,test)
    p1=predict(train,test);p2=predict(train_purchase(train),test)
    folder=root/"short-option-rotation-development/live-complete"
    results=dict(auto=audit(test,p1,np.ones_like(retained)),retain=audit(test,p1,retained),two_stage=audit(test,p2,retained))
    atomic(folder/"RESCUE_RANKING.json",dict(independent=False,runner=hash_file(Path(__file__)),source=hash_file(folder/"RESCUE_ADOPTION.json"),
          results=results,scope="Entire nonnegative price path for the already trained purchase scores including all order switches and intervals, keeping the full bill. Target-label oracle among budget-feasible prices for diagnosis only. Gain ranks count positions within each seed at zero token price; separate maxima need not share one price."))
    for n,z in results.items():
        print(n,[(k,v['correct']) for k,v in z['best_budget_feasible']['stats'].items()],[(k,v['fix_ranks']) for k,v in z['gain_diagnostics'].items()])


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
