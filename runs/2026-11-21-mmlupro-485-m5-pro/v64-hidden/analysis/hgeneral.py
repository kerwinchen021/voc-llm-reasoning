"""Generalisation of the v64 hidden probe beyond the training distribution (hidden-only features):
 (a) cross-dataset: train on MMLU-Pro questions, test on TabMWP, and vice versa (same model, L, T);
 (b) cross-thinking-cap: train on one L, test on another L (same model, T), question folds kept disjoint.
Reports AUC and 8-sample weighted-vote accuracy vs majority vote on the test side."""
import json, sys, os, hashlib, numpy as np
from collections import defaultdict, Counter
exec(open('hprobe.py').read().split('out = {}')[0])
def data(stage, T):
    st = f'/tmp/all/{stage}'; Hd = np.load(f'{H}/{stage}/hidden_T{T}.npy').astype(np.float32)
    idx = {(q, k): i for i, (q, k) in enumerate(json.load(open(f'{H}/{stage}/index_T{T}.json')))}
    S = load2(st, T); S = {q: v for q, v in S.items() if all((q, s['k']) in idx for s in v)}
    return S, Hd, idx
def mat(D, qs):
    S, Hd, idx = D; R, y, keys = [], [], []
    for q in qs:
        for s in S[q]: R.append(Hd[idx[(q, s['k'])]].reshape(-1)); y.append(ok(q, s['a'])); keys.append((q, s['k']))
    return np.array(R), np.array(y), keys
def train_test(Dtr, qtr, Dte, qte):
    Rtr, ytr, _ = mat(Dtr, qtr); Rte, yte, kte = mat(Dte, qte)
    mu = Rtr.mean(0); sd = Rtr.std(0) + 1e-3; Z = (Rtr - mu) / sd
    _, _, Vt = np.linalg.svd(Z[np.random.default_rng(0).choice(len(Z), min(6000, len(Z)), replace=False)], full_matrices=False)
    V = Vt[:32].T; Ptr = Z @ V; ps = Ptr.std(0) + 1e-6; Ptr /= ps; Pte = (((Rte - mu) / sd) @ V) / ps
    w = fitlr(np.c_[np.ones(len(Ptr)), Ptr], ytr, 5.0); p = 1 / (1 + np.exp(-np.clip(np.c_[np.ones(len(Pte)), Pte] @ w, -30, 30)))
    return dict(zip(kte, p)), dict(zip(kte, yte))
def evaluate(D, qs, P, Y):
    S = D[0]; wv, mv = [], []
    for q in qs:
        sc = defaultdict(float); c = Counter()
        for s in S[q]:
            if s['a']: sc[s['a']] += P[(q, s['k'])]; c[s['a']] += 1
        wv.append(ok(q, max(sc, key=sc.get)) if sc else 0)
        if c: top = max(c.values()); mv.append(np.mean([ok(q, a) for a, n in c.items() if n == top]))
        else: mv.append(0)
    keys = list(Y)
    return dict(n=len(qs), auc=round(float(auc([P[k] for k in keys], [Y[k] for k in keys])), 4), vote8=round(100 * np.mean(mv), 2), wvote8=round(100 * np.mean(wv), 2))
res = {}
mode = sys.argv[1]
if mode == 'dataset':
    for stage in sys.argv[2:]:
        for T in ('0.3', '0.6', '1.0'):
            D = data(stage, T); qs = list(D[0]); mm = [q for q in qs if q.startswith('mmlupro')]; tb = [q for q in qs if q.startswith('tabmwp')]
            fold = {q: int(hashlib.sha256(q.encode()).hexdigest(), 16) % 2 for q in qs}
            for name, tr, te in (('mmlu->tab', mm, tb), ('tab->mmlu', tb, mm)):
                P, Y = train_test(D, tr, D, te); r = evaluate(D, te, P, Y)
                # in-domain reference: cross-fitted within the test dataset
                P2, Y2 = {}, {}
                for fo in (0, 1):
                    a, b = train_test(D, [q for q in te if fold[q] != fo], D, [q for q in te if fold[q] == fo]); P2.update(a); Y2.update(b)
                r['in_domain'] = evaluate(D, te, P2, Y2)
                res[f'{stage}_T{T}_{name}'] = r; print(stage, T, name, r, flush=True)
else:  # cross thinking cap, model given as argv[2], caps argv[3:]
    caps = sys.argv[3:]; mo = sys.argv[2]
    for T in ('0.3', '0.6', '1.0'):
        DD = {L: data(f'{mo}_L{L}', T) for L in caps}
        qs = set.intersection(*[set(DD[L][0]) for L in caps]); fold = {q: int(hashlib.sha256(q.encode()).hexdigest(), 16) % 2 for q in qs}
        for Ltr in caps:
            for Lte in caps:
                if Ltr == Lte: continue
                P, Y = {}, {}
                for fo in (0, 1):
                    a, b = train_test(DD[Ltr], [q for q in qs if fold[q] != fo], DD[Lte], [q for q in qs if fold[q] == fo]); P.update(a); Y.update(b)
                r = evaluate(DD[Lte], list(qs), P, Y); res[f'{mo}_T{T}_L{Ltr}->L{Lte}'] = r; print(mo, T, Ltr, '->', Lte, r, flush=True)
json.dump(res, open(f'HGENERAL_{mode}_{"_".join(sys.argv[2:])}.json', 'w'), indent=1)
