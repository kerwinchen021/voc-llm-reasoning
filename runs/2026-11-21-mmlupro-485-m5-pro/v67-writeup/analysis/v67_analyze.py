"""v67: decide WHEN TO STOP THINKING, then write the full answer (Qwen3, v65 traces, write-ups every 32 thinking tokens).
Signals at each point c (multiples of 32 and the end of thinking):
  free : state before any answer (v65b, layers L/2, 3L/4) + c/512 + token log-prob/entropy of the last 16 thinking tokens
  paid : hidden state at the end of the write-up at c (only available if that write-up is generated)
Accounting: 'strict' = every generated token counts (thinking + every write-up generated, kept or discarded);
'final' = thinking + the kept write-up only (decision probes free, the researcher's 22:30 rule).
Policies (per trajectory; A at T=0.3, B at T=0.6; nested choice on one half of the questions, scored on the other):
  fixed-c            : write up at a fixed thinking length c (budget forcing)
  free-stop(theta)   : stop at the first c with p_free >= theta
  free-Q             : fitted-Q stop/continue on the free state, greedy and sampled (tau), lam swept
  paid-stop(theta)   : write up at every c, stop when p_paid >= theta (strict and final accounting)
  vocs-2trace        : VoC-S on these traces (write-up at 128 on A; continue A to 256/512; then B), probe-weighted vote
Usage: python v67_analyze.py WRITEUP_DIR V65B_PRE_DIR OUT_JSON"""
import json, os, sys, glob, hashlib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.expanduser('~/w/grader')); from voc_baseline.grading import grade_answer
Q = {json.loads(l)['id']: json.loads(l) for f in ('cohort477.jsonl', 'cohort623.jsonl') for l in open(os.path.expanduser(f'~/w/{f}'))}
BUD = [int(x) for x in os.environ.get('BUDGETS', '300 400 500 600 700 800 1000').split()]


def fold(q): return int(hashlib.sha256(('v67-fold/' + q).encode()).hexdigest(), 16) % 2


def ok(q, a, cache={}):
    if a is None: return 0.0
    k = (q, a)
    if k not in cache: cache[k] = float(grade_answer('\\boxed{' + a + '}', Q[q]['answer'], Q[q]['grader']).correct)
    return cache[k]


def load(wdir, pdir):
    H = np.load(os.path.join(wdir, 'hidden.npy')).astype(np.float32)
    pre = {}
    for f in sorted(glob.glob(os.path.join(pdir, '*_pre.jsonl'))):
        P = np.load(f[:-6] + '.npy')
        for l in open(f):
            r = json.loads(l); pre[(r['id'], r['k'])] = (r, P[r['h0']:r['h0'] + len(r['pos'])])
    T = {}
    for l in open(os.path.join(wdir, 'writeups.jsonl')):
        r = json.loads(l); key = (r['id'], r['k'])
        pts = r['points']; c = np.array([p['c'] for p in pts])
        okv = np.array([ok(r['id'], p['boxed'] if p['boxed'] is not None else p['forced']) for p in pts])
        n = np.array([p['n'] + p['forced_n'] for p in pts], float)
        paid = H[[p['h'] for p in pts]].reshape(len(pts), -1)
        if key in pre:
            pr, PS = pre[key]; pos = np.array(pr['pos'])
            idx = np.array([int(np.argmin(np.abs(pos - x))) for x in c])
            free = np.hstack([PS[idx].reshape(len(c), -1).astype(np.float32),
                              np.c_[c / 512, np.array(pr['lp_mean'])[idx], np.array(pr['ent'])[idx], np.array(pr['lp_min'])[idx]]])
        else:
            free = np.c_[c / 512]
        ans = [p['boxed'] if p['boxed'] is not None else p['forced'] for p in pts]
        T[key] = dict(c=c, ok=okv, n=n, paid=paid, free=free, ans=ans, T=r['T'])
    return T


def heads(T, tr, te, feat, k=48):
    X = np.vstack([T[q][feat] for q in tr]); y = np.concatenate([T[q]['ok'] for q in tr])
    sc = StandardScaler().fit(X); kk = min(k, X.shape[1]); pca = PCA(kk, random_state=0).fit(sc.transform(X))
    Z = lambda A: pca.transform(sc.transform(A))
    lr = LogisticRegression(C=0.1, max_iter=2000).fit(Z(X), y)
    return {q: lr.predict_proba(Z(T[q][feat]))[:, 1] for q in tr + te}, Z


def expected(s, okv, cost):
    s = s.copy(); s[-1] = 1.0; P = np.cumprod(np.r_[1.0, 1 - s[:-1]]); w = P * s
    return float((w * okv).sum()), float((w * cost).sum())


def main():
    wdir, pdir, outp = sys.argv[1:4]
    T = load(wdir, pdir); keys = sorted(T); qs = sorted({q for q, k in keys})
    stats = dict(traj=len(keys), acc_end=float(np.mean([T[k]['ok'][-1] for k in keys])), acc_oracle=float(np.mean([T[k]['ok'].max() for k in keys])))
    print(json.dumps(stats), flush=True)
    rows = []
    for f in (0, 1):
        trq = [q for q in qs if fold(q) != f]; teq = [q for q in qs if fold(q) == f]
        tr = [k for k in keys if k[0] in trq]; te = [k for k in keys if k[0] in teq]
        pf, Zf = heads(T, tr, te, 'free'); pp, _ = heads(T, tr, te, 'paid')
        def ev(keyset, policy):
            a = t = 0.0
            for k in keyset:
                s, cost = policy(k); x, y = expected(s, T[k]['ok'], cost); a += x; t += y
            return a / len(keyset), t / len(keyset)
        final_cost = lambda k: T[k]['c'] + T[k]['n']
        strict_cost = lambda k: T[k]['c'] + np.cumsum(T[k]['n'])
        for c0 in (32, 64, 96, 128, 192, 256, 320, 384, 448, 512):
            pol = lambda k, c0=c0: ((T[k]['c'] >= c0).astype(float), final_cost(k))
            rows.append(('fixed', str(c0), f, *ev(te, pol), *ev(tr, pol)))
        for th in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
            pol = lambda k, th=th: ((pf[k] >= th).astype(float), final_cost(k))
            rows.append(('free-stop', str(th), f, *ev(te, pol), *ev(tr, pol)))
            polp = lambda k, th=th: ((pp[k] >= th).astype(float), strict_cost(k))
            rows.append(('paid-stop-strict', str(th), f, *ev(te, polp), *ev(tr, polp)))
            polf = lambda k, th=th: ((pp[k] >= th).astype(float), final_cost(k))
            rows.append(('paid-stop-final', str(th), f, *ev(te, polf), *ev(tr, polf)))
        # fitted-Q on the free state (stop value = p_free - lam * write-up tokens), greedy and sampled
        for lam in (0.0, 0.05, 0.1, 0.2, 0.35, 0.6, 1.0):
            cont = None
            for _ in range(3):
                Xc, yc = [], []
                for k in tr:
                    t = T[k]; qs_ = pf[k] - lam * t['n'] / 1024
                    qc = cont.predict(Zf(t['free'])) if cont is not None else np.full(len(t['c']), 1e9)
                    v = np.zeros(len(t['c'])); v[-1] = t['ok'][-1] - lam * t['n'][-1] / 1024
                    for i in range(len(t['c']) - 2, -1, -1):
                        cv = v[i + 1] - lam * (t['c'][i + 1] - t['c'][i]) / 1024; sv = t['ok'][i] - lam * t['n'][i] / 1024
                        v[i] = sv if qs_[i] > qc[i] else cv; Xc.append(Zf(t['free'][i:i + 1])[0]); yc.append(cv)
                cont = Ridge(alpha=10.0).fit(np.array(Xc), np.array(yc))
            QC = {k: cont.predict(Zf(T[k]['free'])) for k in tr + te}
            g = lambda k: ((pf[k] - lam * T[k]['n'] / 1024 > QC[k]).astype(float), final_cost(k))
            rows.append(('free-Q-greedy', str(lam), f, *ev(te, g), *ev(tr, g)))
            for tau in (0.01, 0.03, 0.1):
                sm = lambda k, tau=tau: (1 / (1 + np.exp(-np.clip((pf[k] - lam * T[k]['n'] / 1024 - QC[k]) / tau, -50, 50))), final_cost(k))
                rows.append(('free-Q-sampled', str((lam, tau)), f, *ev(te, sm), *ev(tr, sm)))
        # VoC-S on these traces: A at 128 -> continue A to 256 / 512 -> B at 512; stop when p_paid >= theta (first) or margin >= tau
        def vocs(keyset, ladder, theta, tau, M):
            a = t = 0.0; n = 0
            for q in sorted({k[0] for k in keyset}):
                if (q, 0) not in T or (q, 1) not in T: continue
                sc, cost, used = {}, 0.0, 0
                steps = [(0, c) for c in ladder] + [(1, ladder[-1])]
                for i, (kk, cap) in enumerate(steps[:M]):
                    tt = T[(q, kk)]; j = int(np.argmin(np.abs(tt['c'] - min(cap, tt['c'][-1]))))
                    think = tt['c'][j] - (used if kk == 0 else 0)
                    if kk == 0: used = tt['c'][j]
                    cost += max(0, think) + tt['n'][j]
                    if tt['ans'][j] is not None: sc[tt['ans'][j]] = sc.get(tt['ans'][j], 0) + pp[(q, kk)][j]
                    s = sorted(sc.values(), reverse=True) + [0, 0]
                    if i == 0 and pp[(q, kk)][j] >= theta: break
                    if i >= 1 and s[0] - s[1] >= tau: break
                best = max(sc, key=sc.get) if sc else None
                a += ok(q, best); t += cost; n += 1
            return a / max(1, n), t / max(1, n)
        for lad in ((128, 512), (128, 256, 512), (64, 256, 512), (256, 512)):
            for th in (0.4, 0.5, 0.6, 0.7, 0.8, 1.01):
                for tau in (0.3, 0.6, 1.0):
                    for M in (2, 3, 4):
                        rows.append(('vocs-2trace', str((lad, th, tau, M)), f, *vocs(te, lad, th, tau, M), *vocs(tr, lad, th, tau, M)))
        print('fold', f, 'done', flush=True)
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
                b = max(cand, key=lambda r: r[5]); got.append((b[1], b[3], b[4]))
            if got: nested[key][B] = dict(acc=100 * np.mean([g[1] for g in got]), tok=float(np.mean([g[2] for g in got])), cfg=[g[0] for g in got])
    json.dump(dict(stats=stats, nested=nested, rows=[[x if not isinstance(x, np.floating) else float(x) for x in r] for r in rows]),
              open(outp, 'w'), indent=1, default=float)
    for B in BUD:
        print(B, ' | '.join(f"{n}={nested[n][B]['acc']:.1f}@{nested[n][B]['tok']:.0f}" for n in sorted(nested) if B in nested[n]))


if __name__ == '__main__':
    main()
