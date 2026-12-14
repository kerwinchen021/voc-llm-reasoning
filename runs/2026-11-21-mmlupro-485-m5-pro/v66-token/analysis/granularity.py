"""Decision granularity vs greedy/sampled gap (v66 data, same trajectories): D in 1..64, nested at budgets."""
import os, sys, json, importlib.util, numpy as np
spec = importlib.util.spec_from_file_location('vb', 'v66/v66b_policy.py'); vb = importlib.util.module_from_spec(spec); spec.loader.exec_module(vb)
va = vb.va
f = int(sys.argv[1]); T = va.load('v66/res'); qs = sorted({q for q, k in T})
F = {g: [q for q in qs if vb.fold(q) == g] for g in (0, 1)}
trk = [(q, k) for q in F[1 - f] for k in (0, 1) if (q, k) in T]; tek = [(q, k) for q in F[f] for k in (0, 1) if (q, k) in T]
st = vb.Setup(T, trk); rows = []
for D in (1, 2, 4, 8, 16, 32, 64):
    for lam in vb.LAMS:
        cont = st.qcont(T, trk, lam, D); QC = {k: va.roll(cont.predict(st.Z[k][:, :-1]), vb.W) for k in T}
        qs_ = lambda k, p: (st.P[k][p] - lam * T[k]['an'][p] / 1024, QC[k][p])
        fn = lambda k, p: (lambda a, b: (a > b).astype(float))(*qs_(k, p))
        rows.append((f'greedy-D{D}', str(lam), f, *vb.evaluate(T, tek, fn, D), *vb.evaluate(T, trk, fn, D)))
        for tau in (0.01, 0.03):
            fs = lambda k, p, tau=tau: (lambda a, b: 1 / (1 + np.exp(-np.clip((a - b) / tau, -50, 50))))(*qs_(k, p))
            rows.append((f'softmax-D{D}', str((lam, tau)), f, *vb.evaluate(T, tek, fs, D), *vb.evaluate(T, trk, fs, D)))
    print(f, D, flush=True)
json.dump([[x if not isinstance(x, np.floating) else float(x) for x in r] for r in rows], open(f'v66/GRAN_f{f}.json', 'w'))
