import os, sys, json, importlib.util, numpy as np
spec = importlib.util.spec_from_file_location('vb', 'v66/v66b_policy.py'); vb = importlib.util.module_from_spec(spec); spec.loader.exec_module(vb)
va = vb.va
def train_pg(T, keys, st, lam, D, steps=300, l2=1e-3):
    cache = {k: (vb.pts_of(T[k]['n'], D),) for k in keys}
    cache = {k: (p, np.c_[st.Z[k][p, :-1], st.P[k][p], np.ones(len(p))], vb.rewards(T[k], p, lam)[0]) for k, (p,) in cache.items()}
    d = next(iter(cache.values()))[1].shape[1]; w = np.zeros(d)
    w[-1] = -np.log(np.mean([len(c[0]) for c in cache.values()]))   # start with one expected stop per trajectory
    m = np.zeros(d); v2 = np.zeros(d)
    for it in range(steps):
        G = np.zeros(d)
        for k, (p, X, R) in cache.items():
            s = 1 / (1 + np.exp(-np.clip(X @ w, -50, 50))); G += (vb.grad_coef(s, R) * s * (1 - s)) @ X
        G = G / len(cache) - l2 * np.r_[w[:-1], 0]
        m = 0.9 * m + 0.1 * G; v2 = 0.999 * v2 + 0.001 * G * G; w += 0.05 * (m / (1 - 0.9 ** (it + 1))) / (np.sqrt(v2 / (1 - 0.999 ** (it + 1))) + 1e-8)
    return w
f = int(sys.argv[1]); T = va.load('v66/res'); qs = sorted({q for q, k in T})
F = {g: [q for q in qs if vb.fold(q) == g] for g in (0, 1)}
trk = [(q, k) for q in F[1 - f] for k in (0, 1) if (q, k) in T]; tek = [(q, k) for q in F[f] for k in (0, 1) if (q, k) in T]
st = vb.Setup(T, trk); rows = []
for D in (1, 16):
    for lam in vb.LAMS:
        w = train_pg(T, trk, st, lam, D)
        Xk = lambda k, p: np.c_[st.Z[k][p, :-1], st.P[k][p], np.ones(len(p))]
        fp = lambda k, p, w=w: 1 / (1 + np.exp(-np.clip(Xk(k, p) @ w, -50, 50)))
        fpg = lambda k, p, w=w: (Xk(k, p) @ w > 0).astype(float)
        rows.append((f'PG-sampled-D{D}', str(lam), f, *vb.evaluate(T, tek, fp, D), *vb.evaluate(T, trk, fp, D)))
        rows.append((f'PG-greedy-D{D}', str(lam), f, *vb.evaluate(T, tek, fpg, D), *vb.evaluate(T, trk, fpg, D)))
        print(f, D, lam, rows[-2][3:5], flush=True)
json.dump(dict(rows=[[x if not isinstance(x, np.floating) else float(x) for x in r] for r in rows], gate_use=[]), open(f'v66/PG_f{f}.json', 'w'), default=float)
