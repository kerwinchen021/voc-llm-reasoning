"""Nested check for the learned allocation: choose (ladder, M, theta, tau) on one question fold for each budget, evaluate on the
other fold; same for the best fixed strategy. Reports both directions and the average."""
import pickle, sys, json, hashlib, numpy as np
from collections import defaultdict, Counter
exec(open('gated.py').read().split("ladders = {")[0].replace("mo = sys.argv[1]", "mo = sys.argv[1]"))
allq = list(qs); fold = {q: int(hashlib.sha256(q.encode()).hexdigest(), 16) % 2 for q in allq}
ladders = {'128>512x': [(128, '0.3'), (512, '0.3')] + [(512, '0.6')] * 7, '128>256x': [(128, '0.3'), (256, '0.3')] + [(256, '0.6')] * 7,
           '256>512x': [(256, '0.3'), (512, '0.3')] + [(512, '0.6')] * 7, '128x': [(128, '0.3')] + [(128, '0.6')] * 7,
           '128>512x@1.0': [(128, '0.3'), (512, '0.3')] + [(512, '1.0')] * 7, '256>512x@1.0': [(256, '0.3'), (512, '0.3')] + [(512, '1.0')] * 7,
           '128>256>512x': [(128, '0.3'), (256, '0.3'), (512, '0.3')] + [(512, '0.6')] * 6, '128>512x@mix': [(128, '0.3'), (512, '0.3'), (512, '0.6'), (512, '0.6')] + [(512, '1.0')] * 5,
           '256x': [(256, '0.3')] + [(256, '0.6')] * 7}
def evalset(subset):
    global qs; qs = subset; L, F = [], []
    for name, lad in ladders.items():
        for M in (2, 3, 4, 6, 9):
            for theta in (0.3, 0.5, 0.7, 0.8, 0.9, 1.01):
                for tau in (0.3, 0.6, 1.0, 2.5):
                    a, t, e = run(lad[:M], theta, tau); L.append((name, M, theta, tau, t, a, e))
            a, t, e = run(lad[:M], 0, 0, learned=False); F.append(('esc', name, M, t, a))
    for key in keys:
        for K in (1, 2, 4, 8):
            acc = tok = 0
            for q in qs:
                ss = S[key][q][:K]; tok += sum(s[2] for s in ss); c = Counter(s[1] for s in ss if s[1])
                if c: top = max(c.values()); acc += np.mean([next(s[3] for s in ss if s[1] == a_) for a_, n_ in c.items() if n_ == top])
            F.append(('vote', key, K, round(tok / len(qs)), round(100 * acc / len(qs), 2)))
    return L, F
out = {}
for tr in (0, 1):
    Ltr, Ftr = evalset([q for q in allq if fold[q] == tr]); Lte, Fte = evalset([q for q in allq if fold[q] != tr])
    Lmap = {r[:4]: r for r in Lte}; Fmap = {r[:3]: r for r in Fte}
    for B in (600, 800, 1000, 1500, 2000, 3000):
        bl = max((r for r in Ltr if r[4] <= B), key=lambda r: r[5], default=None); bf = max((r for r in Ftr if r[3] <= B), key=lambda r: r[4], default=None)
        if not bl or not bf: continue
        tl = Lmap[bl[:4]]; tf = Fmap[bf[:3]]
        out.setdefault(B, []).append(dict(learned=(tl[5], tl[4], tl[6]), fixed=(tf[4], tf[3]), cfg_l=str(bl[:4]), cfg_f=str(bf[:3])))
for B, v in out.items():
    l = np.mean([x['learned'][0] for x in v]); lt = np.mean([x['learned'][1] for x in v]); e = np.mean([x['learned'][2] for x in v])
    f = np.mean([x['fixed'][0] for x in v]); ft = np.mean([x['fixed'][1] for x in v])
    print(f'{mo} B<={B}: learned {l:.2f}% @{lt:.0f} (escalated {e:.0f}%) vs fixed {f:.2f}% @{ft:.0f}  diff {l-f:+.2f} pp')
json.dump({str(k): v for k, v in out.items()}, open(f'GATED_NESTED_EXT_{mo}.json', 'w'), indent=1)
