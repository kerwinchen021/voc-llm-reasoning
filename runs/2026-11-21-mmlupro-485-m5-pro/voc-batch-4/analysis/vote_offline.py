"""Offline: cheap voting / gated resampling on top of v60 (p64 cascade, cap C), 4 seeds, RTX 5090, vs Original70 (same card)."""
import json, glob, re, math, itertools, random, sys
from collections import defaultdict, Counter
R='/home/claude/v60run'
def norm(a):
    if not a: return None
    m=re.search(r'\\boxed\s*\{(.*)\}', a, re.S); s=(m.group(1) if m else a).strip().replace(' ','').replace('$','').replace(',','')
    try: return str(round(float(s),6))
    except: return s
def load_v(variant):
    out={}
    pats=[f'{R}/batch1/out/batches/{variant}/*/*.json',f'{R}/batch2/out/batches/{variant}/*/*.json',f'{R}/batch3/out/batches/{variant}/*/*.json']
    for p in pats:
        for f in glob.glob(p):
            b=json.load(open(f))
            for r in b['arm']['rows']:
                lr=r.get('late_readout') or {}
                sig=b['signals'].get(r['id'],{}).get('answer') or {}
                lp=sig.get('lp') or []
                out[(b['panel'],r['id'],r['seed'])]=dict(pred=norm(r['accepted']),correct=bool(r['correct']),cost=r['output_tokens'],
                    margin=lr.get('margin'), mlp=(sum(lp)/len(lp) if lp else None))
    return out
def load_o70():
    out={}
    for d in ('o70-5090','o70s'):
        for f in glob.glob(f'{R}/{d}/out/batches/*/*.json'):
            b=json.load(open(f))
            for r in b['arms']['original70']['rows']:
                out[(b['panel'],r['problem_id'],r['seed'])]=dict(correct=bool(r['correct']),cost=r['full_generated_tokens'])
    return out
def main(variant):
    V=load_v(variant); O=load_o70()
    seeds=sorted({k[2] for k in V}); print(variant,'seeds',seeds, len(V))
    qs=defaultdict(dict)
    for (p,q,s),v in V.items(): qs[(p,q)][s]=v
    qs={k:v for k,v in qs.items() if len(v)==4 and all((k[0],k[1],s) in O for s in seeds)}
    def good(rows,pred): return any(r['pred']==pred and r['correct'] for r in rows)
    def policy(name, fn):
        res=defaultdict(lambda:[0,0,0,0,0])  # per panel/seed: n, ok, ok0, cost, cost0
        for (p,q),d in qs.items():
            for i,s in enumerate(seeds):
                order=[seeds[(i+j)%4] for j in range(4)]
                rows=[d[x] for x in order]
                pred,cost=fn(rows)
                o=O[(p,q,s)]; c=res[(p,s)]
                c[0]+=1; c[1]+=good(list(d.values()),pred) if pred is not None else 0; c[2]+=o['correct']; c[3]+=cost; c[4]+=o['cost']
        cells={k:(100*(v[1]-v[2])/v[0], 100*(1-v[3]/v[4])) for k,v in sorted(res.items())}
        passed=sum(dl>=0.1 and sv>=50 for dl,sv in cells.values())
        tot=[sum(v[i] for v in res.values()) for i in range(5)]
        print(f"{name:38s} Δ{100*(tot[1]-tot[2])/tot[0]:+5.2f}pp save{100*(1-tot[3]/tot[4]):5.1f}% pass {passed}/8 worst {min(c[0] for c in cells.values()):+5.2f} minsave {min(c[1] for c in cells.values()):4.1f}")
        return cells
    policy('single', lambda r:(r[0]['pred'],r[0]['cost']))
    def agree2(r):
        if r[0]['pred']==r[1]['pred']: return r[0]['pred'],r[0]['cost']+r[1]['cost']
        c=Counter(x['pred'] for x in r[:3]); p=c.most_common(1)[0][0] if c.most_common(1)[0][1]>1 else r[0]['pred']
        return p, sum(x['cost'] for x in r[:3])
    policy('agree2-else3', agree2)
    policy('vote3', lambda r:((lambda c:c.most_common(1)[0][0] if c.most_common(1)[0][1]>1 else r[0]['pred'])(Counter(x['pred'] for x in r[:3])), sum(x['cost'] for x in r[:3])))
    for key in ('margin','mlp'):
        vals=sorted(v[key] for d in qs.values() for v in d.values() if v[key] is not None)
        for qt in (0.1,0.2,0.3,0.4):
            th=vals[int(qt*len(vals))]
            def gated(r,th=th,key=key):
                m=r[0][key]
                if m is not None and m>=th: return r[0]['pred'],r[0]['cost']
                if r[1]['pred']==r[0]['pred']: return r[0]['pred'],r[0]['cost']+r[1]['cost']
                c=Counter(x['pred'] for x in r[:3]); p=c.most_common(1)[0][0] if c.most_common(1)[0][1]>1 else r[0]['pred']
                return p, sum(x['cost'] for x in r[:3])
            policy(f'gated[{key}<q{qt}]+agree2', gated)
if __name__=='__main__':
    for v in sys.argv[1:]: main(v)
