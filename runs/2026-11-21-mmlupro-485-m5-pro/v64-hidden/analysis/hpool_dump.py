"""One hidden-state probe per model, pooled over all 9 (thinking cap, temperature) settings; cross-fitted over two question
folds (same question split for every setting, so no question is ever in train and test). For every setting: weighted vote at
K=1..8 and a tau sweep of the weighted stop rule -> a selector frontier; fit A(B)=a+b ln B on the selector frontier."""
import json, sys, os, hashlib, numpy as np
from collections import defaultdict, Counter
exec(open('hprobe.py').read().split('out = {}')[0])
HB = H.replace('v64-hidden', 'v64b-hidden')
def hpath(stage, T):
    for base in (H, HB):
        if os.path.exists(f'{base}/{stage}/hidden_T{T}.npy'): return base
mo = sys.argv[1]; stages = [f'{mo}_L{L}' for L in (128, 256, 512)]; Ts = ('0.3', '0.6', '1.0')
D = {}
for st in stages:
    for T in Ts:
        base = hpath(st, T); Hd = np.load(f'{base}/{st}/hidden_T{T}.npy').astype(np.float32)
        idx = {(q, k): i for i, (q, k) in enumerate(json.load(open(f'{base}/{st}/index_T{T}.json')))}
        S = load2(f'/tmp/all/{st}', T); S = {q: v for q, v in S.items() if all((q, s['k']) in idx for s in v)}
        D[(st, T)] = (S, Hd, idx)
qs = set.intersection(*[set(v[0]) for v in D.values()]); fold = {q: int(hashlib.sha256(q.encode()).hexdigest(), 16) % 2 for q in qs}
P = {}
for fo in (0, 1):
    R, y = [], []
    for key, (S, Hd, idx) in D.items():
        for q in qs:
            if fold[q] == fo: continue
            for s in S[q]: R.append(Hd[idx[(q, s['k'])]].reshape(-1)); y.append(ok(q, s['a']))
    R = np.array(R); y = np.array(y); mu = R.mean(0); sd = R.std(0) + 1e-3
    sub = np.random.default_rng(0).choice(len(R), min(12000, len(R)), replace=False); Z = (R[sub] - mu) / sd
    _, _, Vt = np.linalg.svd(Z, full_matrices=False); V = Vt[:48].T
    Ptr = ((R - mu) / sd) @ V; ps = Ptr.std(0) + 1e-6; Ptr /= ps
    w = fitlr(np.c_[np.ones(len(Ptr)), Ptr], y, 5.0); del R
    for key, (S, Hd, idx) in D.items():
        for q in qs:
            if fold[q] != fo: continue
            X = np.array([Hd[idx[(q, s['k'])]].reshape(-1) for s in S[q]]); Z = (((X - mu) / sd) @ V) / ps
            p = 1 / (1 + np.exp(-np.clip(np.c_[np.ones(len(Z)), Z] @ w, -30, 30)))
            for s, pv in zip(S[q], p): P[(key, q, s['k'])] = pv
import pickle
pickle.dump({k: float(v) for k, v in P.items()}, open(f'HPOOL_P_{mo}.pkl', 'wb'))
pickle.dump({key: {q: [(s['k'], s['a'], s['tok'], ok(q, s['a'])) for s in S[q]] for q in qs} for key, (S, Hd, idx) in D.items()}, open(f'HPOOL_S_{mo}.pkl', 'wb'))
out = {}; pts = []
for key, (S, Hd, idx) in D.items():
    keys = [(key, q, s['k']) for q in qs for s in S[q]]; ys = [ok(q, s['a']) for q in qs for s in S[q]]
    r = dict(auc=round(float(auc([P[k] for k in keys], ys)), 4))
    for K in (1, 2, 4, 8):
        wv, mv, tk = [], [], []
        for q in qs:
            sc = defaultdict(float); c = Counter()
            for s in S[q][:K]:
                if s['a']: sc[s['a']] += P[(key, q, s['k'])]; c[s['a']] += 1
            wv.append(ok(q, max(sc, key=sc.get)) if sc else 0); tk.append(sum(s['tok'] for s in S[q][:K]))
            top = max(c.values()) if c else 0; mv.append(np.mean([ok(q, a) for a, n in c.items() if n == top]) if c else 0)
        r[f'vote{K}'] = round(100 * np.mean(mv), 2); r[f'wvote{K}'] = round(100 * np.mean(wv), 2); r[f'tok{K}'] = round(np.mean(tk))
        pts.append((r[f'tok{K}'], r[f'wvote{K}'], f'{key[0]}/T{key[1]} wvote K={K}'))
    for tau in (0.3, 0.5, 0.8, 1.2, 1.6, 2.0, 3.0):
        c = t = 0
        for q in qs:
            ss = S[q]
            for k in range(2, 9):
                sc = defaultdict(float)
                for s in ss[:k]:
                    if s['a']: sc[s['a']] += P[(key, q, s['k'])]
                v = sorted(sc.values(), reverse=True) + [0, 0]
                if v[0] - v[1] >= tau or k == 8: break
            c += ok(q, max(sc, key=sc.get) if sc else None); t += sum(s['tok'] for s in ss[:k])
        r[f'stop{tau}'] = [round(100 * c / len(qs), 2), round(t / len(qs))]; pts.append((round(t / len(qs)), round(100 * c / len(qs), 2), f'{key[0]}/T{key[1]} stop tau={tau}'))
    out[f'{key[0]}_T{key[1]}'] = r; print(key, r['auc'], 'vote8', r['vote8'], 'wvote8', r['wvote8'], 'stop0.8', r['stop0.8'], 'stop1.6', r['stop1.6'], flush=True)
pts.sort(); f = []; b = -1
for p in pts:
    if p[1] > b: b = p[1]; f.append(p)
x = np.log([p[0] for p in f]); yv = np.array([p[1] for p in f]) / 100; B1, A1 = np.polyfit(x, yv, 1)
r2 = 1 - ((yv - (A1 + B1 * x)) ** 2).sum() / ((yv - yv.mean()) ** 2).sum()
out['_frontier'] = dict(points=f, a=round(A1, 4), b=round(B1, 4), r2=round(r2, 3))
print('selector frontier', [(p[0], p[1]) for p in f], 'fit a=%.3f b=%.4f R2=%.3f' % (A1, B1, r2))
json.dump(out, open(f'HPOOL_{mo}.json', 'w'), indent=1)
