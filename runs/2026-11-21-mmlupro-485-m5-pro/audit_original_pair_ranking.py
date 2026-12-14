"""Distinguish missed budget price from rank error for the feasible one-purchase ARC route."""
from pathlib import Path
import sys

import numpy as np
from fit_range_actions import arc_menu
from fit_range_original_pairs import PRICES, ROOT, predict
from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file


def run(root):
    out=root/ROOT/"range-training-mixed/original-pairs";model=read(out/"FROZEN.json")["fits"]["twenty_four"]
    rows=arc_menu(root);pred=predict(model["model"],rows);n=len(rows)
    assert n==23
    fixed=np.array([r["outcomes"] for r in rows])[:,:,1,:]
    original=np.array([[r["baseline"][s] for s in ("103303","103307")] for r in rows])
    f=fixed.sum(axis=0);o=original.sum(axis=0)
    def passes(t):
        return bool(np.all(t[:,0]>o[:,0]) and np.all(2*t[:,1]<=o[:,1]) and np.all(t[:,2]<=o[:,2]))
    winners=[i for i in range(n) if passes(f+original[i]-fixed[i])]
    assert len(winners)>=1
    def rank(scores):
        order=np.argsort(-scores,kind="stable")
        return min(int(np.where(order==i)[0][0])+1 for i in winners)
    prices={}
    for p in PRICES[:-1]:
        score=pred[:,0]-p*pred[:,1]
        order=np.argsort(-score,kind="stable")
        choices=np.concatenate([f[None],f+np.cumsum((original-fixed)[order],axis=0)])
        prices[str(p)]=dict(first_winning_singleton_rank=rank(score),positive=int(sum(score>0)),
            top_k_passing=[k for k,t in enumerate(choices) if passes(t)])
    cheap_room=(o[:,1]//2-f[:,1]).tolist()
    winners_detail={rows[i]["id"]:dict(complete_cost_delta=(original[i]-fixed[i]).tolist(),
        rank_at_selected_price=1+int(np.count_nonzero((pred[:,0]-model["selected"]["price"]*pred[:,1])>
                              (pred[i,0]-model["selected"]["price"]*pred[i,1])))) for i in winners}
    atomic(out/"RANK_DIAGNOSTIC.json",dict(independent=False,source=hash_file(out/"FROZEN.json"),
        component=hash_file(out/"TRANSFER.json"),remaining_generated_if_all_fixed=cheap_room,
        winning_singletons=winners_detail,by_price=prices,scope="Uses ARC development labels only for the diagnostic. Evaluate every top-k budget under each source-priced frozen ranking; no policy tuned on this result."))
    print(cheap_room,winners_detail,prices)

if __name__=="__main__":run(Path(sys.argv[1]).resolve())
