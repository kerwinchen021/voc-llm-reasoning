"""Paired bootstrap (resampling questions) for v66b nested picks: ours vs the best rule at the same budget."""
import json, importlib.util, numpy as np, ast
spec = importlib.util.spec_from_file_location('vb', 'v66/v66b_policy.py'); vb = importlib.util.module_from_spec(spec); spec.loader.exec_module(vb)
va = vb.va
import os; N = json.load(open(os.environ['NESTED']))['nested']
T = va.load(os.environ['RES']); qs = sorted({q for q, k in T}); F = {g: [q for q in qs if vb.fold(q) == g] for g in (0, 1)}
ST = {}
def per_traj(method, cfg, f):
    trk = [(q, k) for q in F[1 - f] for k in (0, 1) if (q, k) in T]; tek = [(q, k) for q in F[f] for k in (0, 1) if (q, k) in T]
    if f not in ST: ST[f] = vb.Setup(T, trk)
    st = ST[f]; out = {}
    if method in ('fixed', 'dynasor', 'deer', 'probe'):
        c = float(cfg)
        cond = {'fixed': lambda t, i: i + 1 >= c, 'dynasor': lambda t, i: t['answers'][i] is not None and t['same'][i] >= c,
                'deer': lambda t, i: np.exp(t['alp'][i]) >= c and i >= 8}.get(method)
        for k in tek:
            p = vb.pts_of(T[k]['n'], 1)
            s = (st.P[k][p] >= c).astype(float) if method == 'probe' else np.array([1.0 if cond(T[k], i) else 0.0 for i in p])
            _, w = vb.expected(s, T[k]['ok'][p]); out[k] = ((w * T[k]['ok'][p]).sum(), (w * (p + 1 + T[k]['an'][p])).sum())
        return out
    lam, tau = ast.literal_eval(cfg); D = 1
    cont = st.qcont(T, trk, lam, D); QC = {k: va.roll(cont.predict(st.Z[k][:, :-1]), vb.W) for k in T}
    g = vb.train_gate(T, trk, st, cont, lam, tau, D) if method == 'Q-gate-D1' else None
    for k in tek:
        p = vb.pts_of(T[k]['n'], D); a = st.P[k][p] - lam * T[k]['an'][p] / 1024; b = QC[k][p]
        soft = 1 / (1 + np.exp(-np.clip((a - b) / tau, -50, 50)))
        if g is not None: w_ = 1 / (1 + np.exp(-(st.Z[k][p] @ g))); s = w_ * (a > b) + (1 - w_) * soft
        else: s = soft
        _, w = vb.expected(s, T[k]['ok'][p]); out[k] = ((w * T[k]['ok'][p]).sum(), (w * (p + 1 + T[k]['an'][p])).sum())
    return out
res = {}
for B in os.environ.get('BUDS','300 400').split():
    rules = [(N[m][B]['acc'], m) for m in ('fixed', 'dynasor', 'deer', 'probe') if B in N[m]]
    rule = max(rules)[1]
    for ours in ('Q-gate-D1', 'Q-softmax-D1'):
        A, R = {}, {}
        for f in (0, 1):
            A.update(per_traj(ours, N[ours][B]['cfg'][f], f)); R.update(per_traj(rule, N[rule][B]['cfg'][f], f))
        qlist = sorted({q for q, k in A}); rng = np.random.RandomState(0)
        da = {q: np.mean([A[(q, k)][0] - R[(q, k)][0] for k in (0, 1) if (q, k) in A]) for q in qlist}
        d = np.array([da[q] for q in qlist]); boots = [d[rng.randint(0, len(d), len(d))].mean() for _ in range(5000)]
        res[(B, ours)] = dict(rule=rule, diff_pp=100 * d.mean(), ci95=[100 * np.percentile(boots, 2.5), 100 * np.percentile(boots, 97.5)],
                              p_le0=float(np.mean(np.array(boots) <= 0)), tok_ours=np.mean([v[1] for v in A.values()]), tok_rule=np.mean([v[1] for v in R.values()]))
        print(B, ours, json.dumps(res[(B, ours)], default=float), flush=True)
json.dump({f'{k[0]}|{k[1]}': v for k, v in res.items()}, open(os.environ['OUTB'], 'w'), default=float, indent=1)
