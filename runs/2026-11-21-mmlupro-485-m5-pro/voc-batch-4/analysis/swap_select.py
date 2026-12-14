"""Pre-registered selection of the low-confidence resample rule (swap2) on RTX 5090 data.
Rule: run v60 (base variant) once; if the mean answer log-prob < T, run one more v60 sample with the next seed
and keep the answer with the higher mean answer log-prob. T is a quantile of mean answer log-prob (unlabelled).
Selection split = questions with sha256('voc-matrix-holdout/'+id)%5 != 0; hold-out = the rest.
Choice: among (base, q), maximise selection worst-cell Δ subject to selection min-cell saving >= 50.5% (0.5 pp margin);
ties -> higher mean saving."""
import json, hashlib, sys
from collections import defaultdict
import vote_offline as vo
def holdout(q): return int(hashlib.sha256(("voc-matrix-holdout/"+q).encode()).hexdigest(),16)%5==0
O=vo.load_o70()
def evaluate(V, T, split):
    seeds=sorted({k[2] for k in V}); qs=defaultdict(dict)
    for (p,q,s),v in V.items(): qs[(p,q)][s]=v
    res=defaultdict(lambda:[0,0,0,0,0])
    for (p,q),d in qs.items():
        if len(d)<4 or not split(q): continue
        allr=list(d.values())
        for i,s in enumerate(seeds):
            r=[d[seeds[(i+j)%4]] for j in range(2)]
            if r[0]['mlp']>=T: pred,cost=r[0]['pred'],r[0]['cost']
            else:
                b=max(r,key=lambda x:x['mlp']); pred,cost=b['pred'],r[0]['cost']+r[1]['cost']
            o=O[(p,q,s)]; c=res[(p,s)]
            c[0]+=1; c[1]+=any(x['pred']==pred and x['correct'] for x in allr); c[2]+=o['correct']; c[3]+=cost; c[4]+=o['cost']
    cells={f'{k[0]}/{k[1]}':(100*(v[1]-v[2])/v[0],100*(1-v[3]/v[4])) for k,v in res.items()}
    tot=[sum(v[i] for v in res.values()) for i in range(5)]
    return dict(delta=100*(tot[1]-tot[2])/tot[0],save=100*(1-tot[3]/tot[4]),worst=min(a for a,b in cells.values()),
                minsave=min(b for a,b in cells.values()),passed=sum(a>=0.1 and b>=50 for a,b in cells.values()),cells=cells)
out={}
for base in ('p64_c416','p64_c448'):
    V=vo.load_v(base)
    vals=sorted(v['mlp'] for v in V.values())
    for q in (0.0,0.02,0.04,0.06,0.08,0.10):
        T=vals[int(q*len(vals))] if q else -1e9
        out[f'{base}|q{q}']=dict(T=T,selection=evaluate(V,T,lambda x: not holdout(x)),
                                 holdout=evaluate(V,T,lambda x: holdout(x)), all=evaluate(V,T,lambda x: True))
ok=[(v['selection']['worst'],v['selection']['save'],k) for k,v in out.items() if v['selection']['minsave']>=50.5]
pick=max(ok)[2]
for k,v in out.items():
    s,h,a=v['selection'],v['holdout'],v['all']
    print(f"{k:16s} sel worst{s['worst']:+5.2f} minsave{s['minsave']:5.1f} | hold Δ{h['delta']:+5.2f} worst{h['worst']:+5.2f} minsave{h['minsave']:5.1f} | all pass{a['passed']}/8 worst{a['worst']:+5.2f} minsave{a['minsave']:5.1f}{'  <== PICK' if k==pick else ''}")
json.dump(dict(rule=__doc__,pick=pick,grid=out),open('SWAP_SELECTION_5090.json','w'),indent=1)
