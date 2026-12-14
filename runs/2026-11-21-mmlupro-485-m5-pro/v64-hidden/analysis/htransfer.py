"""Transfer test for the v64 hidden probe: train on one temperature (or pool of the other two), test on another, within a model.
Question folds still separate train/test questions. Hidden-only features (32 PCA comps of 2 layers)."""
import json, sys, os, hashlib, numpy as np
from collections import defaultdict
exec(open('hprobe.py').read().split('out = {}')[0])
res = {}
for stage in sys.argv[1:]:
    st = f'/tmp/all/{stage}'; D = {}
    for T in ('0.3', '0.6', '1.0'):
        Hd = np.load(f'{H}/{stage}/hidden_T{T}.npy').astype(np.float32); idx = {(q, k): i for i, (q, k) in enumerate(json.load(open(f'{H}/{stage}/index_T{T}.json')))}
        S = load2(st, T); S = {q: v for q, v in S.items() if all((q, s['k']) in idx for s in v)}
        D[T] = (S, Hd, idx)
    qs = set.intersection(*[set(D[T][0]) for T in D]); fold = {q: int(hashlib.sha256(q.encode()).hexdigest(), 16) % 2 for q in qs}
    def rows(T, f):
        S, Hd, idx = D[T]; R, y, keys = [], [], []
        for q in qs:
            if fold[q] != f: continue
            for s in S[q]: R.append(Hd[idx[(q, s['k'])]].reshape(-1)); y.append(ok(q, s['a'])); keys.append((q, s['k']))
        return np.array(R), np.array(y), keys
    for test in D:
        for train in (test, 'others'):
            trT = [test] if train == test else [t for t in D if t != test]
            P = {}; Y = {}
            for fo in (0, 1):
                Rtr = np.vstack([rows(t, 1 - fo)[0] for t in trT]); ytr = np.concatenate([rows(t, 1 - fo)[1] for t in trT])
                Rte, yte, kte = rows(test, fo)
                mu = Rtr.mean(0); sd = Rtr.std(0) + 1e-3; Z = (Rtr - mu) / sd
                _, _, Vt = np.linalg.svd(Z[np.random.default_rng(0).choice(len(Z), min(6000, len(Z)), replace=False)], full_matrices=False)
                V = Vt[:32].T; Ptr = Z @ V; ps = Ptr.std(0) + 1e-6; Ptr /= ps; Pte = (((Rte - mu) / sd) @ V) / ps
                w = fitlr(np.c_[np.ones(len(Ptr)), Ptr], ytr, 5.0); p = 1 / (1 + np.exp(-np.clip(np.c_[np.ones(len(Pte)), Pte] @ w, -30, 30)))
                for k_, pv, yy in zip(kte, p, yte): P[k_] = pv; Y[k_] = yy
            S = D[test][0]; acc = []
            for q in qs:
                sc = defaultdict(float)
                for s in S[q]:
                    if s['a']: sc[s['a']] += P[(q, s['k'])]
                acc.append(ok(q, max(sc, key=sc.get)) if sc else 0)
            keys = list(Y); r = dict(auc=round(auc([P[k] for k in keys], [Y[k] for k in keys]), 4), wvote8=round(100 * np.mean(acc), 2))
            res[f'{stage}_T{test}_train{"same" if train == test else "otherT"}'] = r; print(stage, 'test T', test, 'train', trT, r, flush=True)
json.dump(res, open('HTRANSFER_%s.json' % '_'.join(sys.argv[1:]), 'w'), indent=1)
