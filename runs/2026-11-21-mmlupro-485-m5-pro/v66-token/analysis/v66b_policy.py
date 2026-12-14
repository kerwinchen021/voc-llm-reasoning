"""v66b: per-token stop/continue policies on the SAME trajectories (each v66 trace is one trajectory; A and B pooled),
decision at every token (or every D tokens), cost = generated tokens (thinking + answer), decision computation free.
  Q-greedy   : stop iff Q_stop > Q_cont (Q heads as in v66, fitted Q iteration on one trace, no restart)
  Q-softmax  : stop with prob softmax([Q_stop, Q_cont]/tau)
  Q-gate     : a learned gate w(x) = sigmoid(g.x) decides, per token, whether to act greedily (prob w) or to sample (1-w):
               pi(stop|x) = w * 1[Q_stop > Q_cont] + (1 - w) * softmax_stop ; g trained by exact gradient of the expected
               objective (accuracy - lam * tokens/1024) on the training half
  PG         : a directly trained stochastic policy pi(stop|x) = sigmoid(w.x + b); w trained by the exact gradient of the
               expected objective (closed-form backward recursion); evaluated sampled (as trained) and greedy (stop iff pi > 0.5)
Rules on the same trajectories: fixed position, probe threshold, answer unchanged r tokens, answer confidence.
Nested: choose (lam, tau, ...) per budget on one half of the questions, score on the other half, both directions.
Usage: python v66b_policy.py RES_DIR OUT_JSON"""
import json, os, sys, hashlib, importlib.util
import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

spec = importlib.util.spec_from_file_location('va', os.path.join(os.path.dirname(__file__), 'v66_analyze.py'))
va = importlib.util.module_from_spec(spec); spec.loader.exec_module(va)
BUD = [int(x) for x in os.environ.get('BUDGETS', '150 200 250 300 350 400 500').split()]
LAMS = [0.0, 0.1, 0.3, 0.6, 1.0]
TAUS = [0.01, 0.03]
W = 16  # decisions read the last 16 tokens' estimates


def fold(q): return va.fold(q)


def pts_of(n, D):
    p = list(range(D - 1, n, D))
    if not p or p[-1] != n - 1: p.append(n - 1)
    return np.array(p)


def expected(s, R):
    """s[i] = P(stop at decision point i | reached), last forced to 1; R[i] = reward if stopping there. Returns E[R], E-weights."""
    s = s.copy(); s[-1] = 1.0
    P = np.cumprod(np.r_[1.0, 1 - s[:-1]])
    w = P * s
    return float((w * R).sum()), w


def grad_coef(s, R):
    """dJ/ds_i = P_i (R_i - V_{i+1}) with V the value-to-go; last point is forced (gradient 0)."""
    n = len(s); s = s.copy(); s[-1] = 1.0
    V = np.zeros(n + 1); V[n - 1] = R[n - 1]
    for i in range(n - 2, -1, -1): V[i] = s[i] * R[i] + (1 - s[i]) * V[i + 1]
    P = np.cumprod(np.r_[1.0, 1 - s[:-1]])
    g = P * (R - V[1:n + 1]); g[-1] = 0.0
    return g


class Setup:
    """Per-fold feature scaling, stop head p(correct now | x), continuation head by fitted Q iteration (single trajectory)."""
    def __init__(self, T, keys):
        X = np.vstack([T[k]['free'] for k in keys]); self.sc = StandardScaler().fit(X)
        y = np.concatenate([T[k]['ok'] for k in keys]); idx = np.random.RandomState(0).permutation(len(y))[:60000]
        self.ps = LogisticRegression(C=0.05, max_iter=1000).fit(self.sc.transform(X[idx]), y[idx])
        self.Z = {}; self.P = {}
        for k in T:
            Z = self.sc.transform(T[k]['free']); self.Z[k] = np.c_[Z, np.ones(len(Z))]; self.P[k] = va.roll(self.ps.predict_proba(Z)[:, 1], W)

    def qcont(self, T, keys, lam, D, iters=3):
        cont = None
        for _ in range(iters):
            Xc, yc = [], []
            for k in keys:
                t = T[k]; p = pts_of(t['n'], D); qs = self.P[k][p] - lam * t['an'][p] / 1024
                qc = va.roll(cont.predict(self.Z[k][:, :-1]), W)[p] if cont is not None else np.full(len(p), 1e9)
                v = np.zeros(len(p)); v[-1] = t['ok'][p[-1]] - lam * t['an'][p[-1]] / 1024
                for i in range(len(p) - 2, -1, -1):
                    cv = v[i + 1] - lam * (p[i + 1] - p[i]) / 1024; sv = t['ok'][p[i]] - lam * t['an'][p[i]] / 1024
                    v[i] = sv if qs[i] > qc[i] else cv
                    Xc.append(self.Z[k][p[i], :-1]); yc.append(cv)
            cont = Ridge(alpha=10.0).fit(np.array(Xc), np.array(yc))
        return cont


def rewards(t, p, lam):
    return t['ok'][p] - lam * (p + 1 + t['an'][p]) / 1024, p + 1 + t['an'][p]


def evaluate(T, keys, stop_fn, D):
    acc = tok = 0.0
    for k in keys:
        t = T[k]; p = pts_of(t['n'], D); s = stop_fn(k, p)
        _, w = expected(s, t['ok'][p]); acc += (w * t['ok'][p]).sum(); tok += (w * (p + 1 + t['an'][p])).sum()
    return acc / len(keys), tok / len(keys)


def train_gate(T, keys, st, cont, lam, tau, D, steps=80, lr=0.5, l2=1e-3):
    d = st.Z[keys[0]].shape[1]; g = np.zeros(d); m = np.zeros(d); v2 = np.zeros(d)
    cache = {}
    for k in keys:
        t = T[k]; p = pts_of(t['n'], D)
        qs = st.P[k][p] - lam * t['an'][p] / 1024; qc = va.roll(cont.predict(st.Z[k][:, :-1]), W)[p]
        hard = (qs > qc).astype(float); z = np.clip((qs - qc) / tau, -50, 50); soft = 1 / (1 + np.exp(-z))
        cache[k] = (p, st.Z[k][p], hard, soft, rewards(t, p, lam)[0])
    for it in range(steps):
        G = np.zeros(d)
        for k, (p, X, hard, soft, R) in cache.items():
            w = 1 / (1 + np.exp(-(X @ g))); s = w * hard + (1 - w) * soft
            G += (grad_coef(s, R) * (hard - soft) * w * (1 - w)) @ X
        G = G / len(cache) - l2 * g
        m = 0.9 * m + 0.1 * G; v2 = 0.999 * v2 + 0.001 * G * G; g += lr * 0.05 * (m / (1 - 0.9 ** (it + 1))) / (np.sqrt(v2 / (1 - 0.999 ** (it + 1))) + 1e-8)
    return g


def train_pg(T, keys, st, lam, D, steps=300, l2=1e-3):
    d = st.Z[keys[0]].shape[1]; w = np.zeros(d); w[-1] = -4.0; m = np.zeros(d); v2 = np.zeros(d)
    cache = {k: (pts_of(T[k]['n'], D),) for k in keys}
    cache = {k: (p, np.c_[st.Z[k][p, :-1], st.P[k][p], np.ones(len(p))], rewards(T[k], p, lam)[0]) for k, (p,) in cache.items()}
    d = next(iter(cache.values()))[1].shape[1]; w = np.zeros(d); w[-1] = -np.log(np.mean([len(c[0]) for c in cache.values()])); m = np.zeros(d); v2 = np.zeros(d)
    for it in range(steps):
        G = np.zeros(d)
        for k, (p, X, R) in cache.items():
            s = 1 / (1 + np.exp(-np.clip(X @ w, -50, 50)))
            G += (grad_coef(s, R) * s * (1 - s)) @ X
        G = G / len(cache) - l2 * np.r_[w[:-1], 0]
        m = 0.9 * m + 0.1 * G; v2 = 0.999 * v2 + 0.001 * G * G; w += 0.05 * (m / (1 - 0.9 ** (it + 1))) / (np.sqrt(v2 / (1 - 0.999 ** (it + 1))) + 1e-8)
    return w


def main():
    res, outp = sys.argv[1], sys.argv[2]
    T = va.load(res); qs = sorted({q for q, k in T})
    F = {f: [q for q in qs if fold(q) == f] for f in (0, 1)}
    rows = []; gate_use = []
    folds = [int(x) for x in os.environ.get('FOLDS', '0 1').split()]
    if os.environ.get('MERGE'):
        for p in os.environ['MERGE'].split():
            d = json.load(open(p)); rows += [tuple(r) for r in d['rows']]; gate_use += d['gate_use']
        folds = []
    for f in folds:
        trk = [(q, k) for q in F[1 - f] for k in (0, 1) if (q, k) in T]; tek = [(q, k) for q in F[f] for k in (0, 1) if (q, k) in T]
        st = Setup(T, trk)
        # rules (same trajectories)
        def rule(cond):
            return lambda k, p: np.array([1.0 if cond(T[k], i) else 0.0 for i in p])
        for Tf in (32, 64, 96, 128, 192, 256, 320, 384, 448, 512):
            fn = rule(lambda t, i, Tf=Tf: i + 1 >= Tf); rows.append(('fixed', str(Tf), f, *evaluate(T, tek, fn, 1), *evaluate(T, trk, fn, 1)))
        for r in (8, 16, 32, 64, 128):
            fn = rule(lambda t, i, r=r: t['answers'][i] is not None and t['same'][i] >= r); rows.append(('dynasor', str(r), f, *evaluate(T, tek, fn, 1), *evaluate(T, trk, fn, 1)))
        for gth in (0.5, 0.7, 0.8, 0.9, 0.95, 0.99):
            fn = rule(lambda t, i, g=gth: np.exp(t['alp'][i]) >= g and i >= 8); rows.append(('deer', str(gth), f, *evaluate(T, tek, fn, 1), *evaluate(T, trk, fn, 1)))
        for th in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
            fn = lambda k, p, th=th: (st.P[k][p] >= th).astype(float); rows.append(('probe', str(th), f, *evaluate(T, tek, fn, 1), *evaluate(T, trk, fn, 1)))
        for D in (1, 16):
            for lam in LAMS:
                cont = st.qcont(T, trk, lam, D)
                QC = {k: va.roll(cont.predict(st.Z[k][:, :-1]), W) for k in T}
                def qs_(k, p): return st.P[k][p] - lam * T[k]['an'][p] / 1024, QC[k][p]
                fn = lambda k, p: (lambda a, b: (a > b).astype(float))(*qs_(k, p))
                rows.append((f'Q-greedy-D{D}', str(lam), f, *evaluate(T, tek, fn, D), *evaluate(T, trk, fn, D)))
                for tau in TAUS:
                    fs = lambda k, p, tau=tau: (lambda a, b: 1 / (1 + np.exp(-np.clip((a - b) / tau, -50, 50))))(*qs_(k, p))
                    rows.append((f'Q-softmax-D{D}', str((lam, tau)), f, *evaluate(T, tek, fs, D), *evaluate(T, trk, fs, D)))
                    g = train_gate(T, trk, st, cont, lam, tau, D)
                    def fg(k, p, g=g, tau=tau):
                        a, b = qs_(k, p); w = 1 / (1 + np.exp(-(st.Z[k][p] @ g)))
                        return w * (a > b) + (1 - w) / (1 + np.exp(-np.clip((a - b) / tau, -50, 50)))
                    rows.append((f'Q-gate-D{D}', str((lam, tau)), f, *evaluate(T, tek, fg, D), *evaluate(T, trk, fg, D)))
                    wv = np.mean([float(np.mean(1 / (1 + np.exp(-(st.Z[k][pts_of(T[k]['n'], D)] @ g))))) for k in tek])
                    gate_use.append(dict(fold=f, D=D, lam=lam, tau=tau, mean_greedy_weight=wv))
                w = train_pg(T, trk, st, lam, D)
                Xk = lambda k, p: np.c_[st.Z[k][p, :-1], st.P[k][p], np.ones(len(p))]
                fp = lambda k, p, w=w: 1 / (1 + np.exp(-np.clip(Xk(k, p) @ w, -50, 50)))
                fpg = lambda k, p, w=w: (Xk(k, p) @ w > 0).astype(float)
                rows.append((f'PG-sampled-D{D}', str(lam), f, *evaluate(T, tek, fp, D), *evaluate(T, trk, fp, D)))
                rows.append((f'PG-greedy-D{D}', str(lam), f, *evaluate(T, tek, fpg, D), *evaluate(T, trk, fpg, D)))
                print(f, D, lam, flush=True)
    if os.environ.get('FOLDS'):
        json.dump(dict(rows=[[x if not isinstance(x, np.floating) else float(x) for x in r] for r in rows], gate_use=gate_use), open(outp, 'w'), default=float)
        return
    fam = {}
    for r in rows: fam.setdefault(r[0], []).append(r)
    nested = {}
    for key, rr in fam.items():
        nested[key] = {}
        for B in BUD:
            got = []
            for f in (0, 1):
                cand = [r for r in rr if r[2] == f and r[6] <= B]
                if not cand: got = None; break
                best = max(cand, key=lambda r: r[5]); got.append((best[1], best[3], best[4]))
            if got: nested[key][B] = dict(acc=100 * np.mean([g[1] for g in got]), tok=float(np.mean([g[2] for g in got])), cfg=[g[0] for g in got])
    end = np.mean([T[k]['ok'][-1] for k in T]); oracle = np.mean([T[k]['ok'].max() for k in T])
    json.dump(dict(stats=dict(trajectories=len(T), acc_end=float(end), acc_oracle=float(oracle)), nested=nested, gate_use=gate_use,
                   rows=[[x if not isinstance(x, np.floating) else float(x) for x in r] for r in rows]), open(outp, 'w'), indent=1, default=float)
    print(json.dumps(dict(acc_end=end, acc_oracle=oracle)))
    for B in BUD:
        print(B, ' | '.join(f"{n}={nested[n][B]['acc']:.1f}@{nested[n][B]['tok']:.0f}" for n in sorted(nested) if B in nested[n]))
    print('gate mean greedy weight by (D,lam,tau):', [(g['D'], g['lam'], g['tau'], round(g['mean_greedy_weight'], 2)) for g in gate_use if g['fold'] == 0][:12])


if __name__ == '__main__':
    main()
