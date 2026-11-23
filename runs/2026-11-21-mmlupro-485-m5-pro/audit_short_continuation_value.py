"""Separate action coverage, half-budget headroom and realized cross-group choices."""
from collections import Counter,defaultdict
from pathlib import Path
import sys

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from continue_capped_short_draft import binding, values
from fit_eligible_repair_value import expanded
from fit_short_repair_value import fit, predict
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from run_short_draft_repair import prepare


def capacity(menu, budget, target=None):
    start=0; correct=0;increments=[]
    for v in menu:
        cost=int(min(v[:,1])); start+=cost
        hits=v[v[:,0]==1,1]
        if len(hits):
            extra=int(min(hits))-cost
            if extra==0:correct+=1
            else:increments.append(extra)
    assert start<=budget
    minimum=None
    if target is not None:
        upgrades=max(0,target-correct)
        if upgrades<=len(increments):minimum=start+sum(sorted(increments)[:upgrades])
    for delta in sorted(increments):
        if start+delta>budget:break
        correct+=1;start+=delta
    return dict(correct=correct,generated=start,budget=budget,target_correct=target,minimum_generated_for_target=minimum)


def classify(pools, decisions):
    results={}
    for group,rows in pools.items():
        picks=decisions[group]["all_states"]["choices"]
        buckets=defaultdict(list)
        for r in rows:buckets[(r["panel"],r["seed"])].append(r)
        for (panel,seed),batch in buckets.items():
            counts=Counter();men=[];ch=cg=0
            for r in batch:
                v=r["v"];act=picks[f'{r["id"]}/{seed}']
                hits=v[:,0];ok=int(hits[act])
                counts.update(n=1,correct=ok,generated=int(v[act,1]),total=int(v[act,2]),wrong_all=int(not hits.any()),
                              wrong_action=int(not ok and hits.any()),missed_restart_only=int(not ok and list(hits)==[0,0,1]),
                              fixed_over_control=int(ok>r["control"][0]),lost_to_control=int(ok<r["control"][0]))
                men.append(v);ch+=int(r["control"][0]);cg+=int(r["control"][1])
            assert counts["n"]==counts["correct"]+counts["wrong_all"]+counts["wrong_action"]
            assert counts["correct"]-ch==counts["fixed_over_control"]-counts["lost_to_control"]
            results[f"{panel}/{seed}"]=dict(actual=counts,control_correct=ch,control_gen=cg,
                                             same_spend_ceiling=capacity(men,counts["generated"]),half_ceiling=capacity(men,cg//2,ch+1))
    return results


def extension_data(root,pools):
    folder=root/"short-draft-continuation-development"
    audit=read(folder/"AUDIT.json")
    reg=checked_batch(folder/"REGISTRATION.json",audit["registration"])
    groups,parents=prepare(root);assert reg["sources"]==parents
    index={(r["id"],r["seed"]):r for grp in pools.values() for r in grp}
    matched=defaultdict(list)
    for panel,files in reg["selected"].items():
        for fname in files:
            batch=groups[panel][fname]
            b=checked_batch(folder/panel/fname,audit["receipts"][panel+"/"+fname])
            assert b["registration"]==audit["registration"] and b["source"]==binding(batch)
            outcomes={r["id"]:r for r in b["rows"]}
            for q,d,c in batch:
                a=outcomes.pop(q["id"],None);i,v,ctrl=values(q,d,c,a)
                r=index[q["id"],c["seed"]]
                assert np.array_equal(r["control"],ctrl) and np.array_equal(r["v"][0],i)
                if a:
                    # A learned decision observes the initial option readout. Even
                    # when the next action ignores it, its full bill is due.
                    ro=d["readout"];v+=np.array([0,ro["generated"],ro["generated"]+ro["submitted"]])
                target="ARC" if panel.startswith("ARC-") else panel
                matched[target].append(dict(r,can_extend=a is not None,menu=np.vstack([r["v"],v])))
            assert not outcomes
    return matched


def extension_prediction(train,test):
    available=[r for r in train if r["can_extend"]]
    keys=np.array([r["id"] for r in available]);ids=np.unique(keys)
    x=np.stack([r["x"] for r in available]);z=np.stack([r["x"] for r in test])
    y=np.stack([r["menu"][3,:2]-r["menu"][0,:2] for r in available]).astype(float)
    y[:,1]/=1024.
    outputs=[]
    for j in range(5):
        freq=Counter(np.random.default_rng(7327+j).choice(ids,len(ids),replace=True))
        w=np.array([freq[k]/2 for k in keys]);scale=StandardScaler().fit(x,sample_weight=w)
        head=Ridge(alpha=20.).fit(scale.transform(x),y,sample_weight=w)
        outputs.append(head.predict(scale.transform(z)))
    return np.mean(outputs,axis=0)


def analyze(root):
    pools=expanded(root);folder=root/"short-draft-continuation-development"
    prev=root/"additional-short-repair-development/ELIGIBILITY_TRANSFER.json"
    decomposition=classify(pools,read(prev)["held_groups"])
    matched=extension_data(root,pools);results={}
    for group,test in matched.items():
        train=[r for k,rows in pools.items() if k!=group for r in rows]
        extra=[r for k,rows in matched.items() if k!=group for r in rows]
        assert {r["id"] for r in train+extra}.isdisjoint(r["id"] for r in test)
        estimate=np.concatenate([predict(test,fit(train)),extension_prediction(extra,test)[:,None,:]],axis=1)
        utility=estimate[:,:,0]-.5*np.maximum(0,estimate[:,:,1])
        utility[[not r["allowed"] for r in test],0]=-np.inf
        utility[[not r["can_extend"] for r in test],2]=-np.inf
        menu_utility=np.column_stack([np.zeros(len(test)),utility])
        old=menu_utility[:,:3].argmax(axis=1);new=menu_utility.argmax(axis=1)
        groups=defaultdict(list)
        for r,a,b in zip(test,old,new,strict=True):
            groups[(r["panel"],r["seed"])].append((r,a,b))
        for (panel,seed),rows in groups.items():
            counts=Counter();menus=[];cg=0;ch=0
            for r,a,b in rows:
                v=r["menu"];menus.append(v);cg+=int(r["control"][1]);ch+=int(r["control"][0])
                counts.update(n=1,used_extension=int(b==3),newly_reachable=int(not v[:3,0].any() and v[3,0]),
                              fixes=int(v[b,0]>v[a,0]),losses=int(v[b,0]<v[a,0]))
                for name,action in (("old",a),("new",b)):
                    h,g,t=map(int,v[action]);counts.update({name+"_correct":h,name+"_gen":g,name+"_total":t})
            results[f"{panel}/{seed}"]=dict(rule=counts,old_ceiling=capacity([v[:3] for v in menus],cg//2,ch+1),new_ceiling=capacity(menus,cg//2,ch+1))
    atomic(folder/"ACTION_VALUE.json",dict(independent=False,source=hash_file(folder/"AUDIT.json"),previous=hash_file(prev),
           runner=hash_file(Path(__file__)),errors_126_questions=decomposition,measured_extension=results,
           scope="Source-held-out five-head predictions at fixed price 0.5. The fourth arm trains only on capped examples from other pilot groups and pays the initial readout. Other arms train on expanded development cohorts. Correct-count ceilings know individual observed outcomes and costs, with per-seed budgets, and cannot guide real decisions. No independent holdout or policy wall timing."))
    for k,v in results.items():print(k,v["rule"]["new_correct"],v["rule"]["used_extension"],v["rule"]["newly_reachable"],v["old_ceiling"]["correct"],v["new_ceiling"]["correct"])


if __name__=="__main__":
    analyze(Path(sys.argv[1]).resolve())
