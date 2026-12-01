"""v66: decide at EVERY thinking token (Qwen3-0.6B, 200 dev questions x 2 traces: A at T=0.3, B at T=0.6).
Cost = generated tokens only (thinking tokens + answer tokens); decision computation is free.
Actions at token t of the current trace: CONTINUE (one more token), STOP (close thinking, answer), RESTART (only on A: drop
A, start B from scratch; tokens already generated still count). A small Q model per action, trained by fitted Q
iteration (backward over tokens) on one half of the questions, evaluated on the other half:
  Q_stop(x)  = p(correct if stopping now | x) - lam * answer_tokens/1024      (logistic head)
  Q_cont(x)  = E[V(next token)] - lam/1024                                    (ridge head, fitted Q iteration)
  Q_rest(x)  = E[V(start of B) | x on A]                                       (ridge head)
Policies: greedy (argmax Q) and stochastic (softmax(Q/tau), exact expectation over the action draws).
State features: 'free' = hidden state after the token (PCA 2x64) + position + token log-prob/entropy (+ rolling means);
'answer' = free + the probe answer's confidence and how long it has been unchanged (decision compute is not charged).
Granularity: decisions every D tokens (D = 1 ... 128) -> accuracy at matched token budgets vs D.
Baselines on the same tokens: fixed stop position; per-token probe threshold (p >= theta); answer unchanged for r tokens
(Dynasor-like); answer-token confidence >= g (DEER-like); natural end of thinking.
Usage: python v66_analyze.py RES_DIR OUT_JSON"""
import json, os, sys, hashlib
import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.expanduser('~/w/grader')); from voc_baseline.grading import grade_answer
Q = {json.loads(l)['id']: json.loads(l) for f in ('cohort477.jsonl', 'cohort623.jsonl') for l in open(os.path.expanduser(f'~/w/{f}'))}
BUD = [int(x) for x in os.environ.get('BUDGETS', '100 150 200 250 300 400 500 600').split()]
LAMS = [0.0, 0.02, 0.05, 0.1, 0.2, 0.35, 0.6, 1.0]
MARGINS = [0.0, 0.03, 0.1]
TAUS = [0.003, 0.01, 0.03]
GRAN = [1, 4, 16, 64]
SMOOTH = int(os.environ.get('SMOOTH', 16))


def fold(q): return int(hashlib.sha256(('v66-fold/' + q).encode()).hexdigest(), 16) % 2


def roll(x, w):
    c = np.cumsum(np.r_[0, x]); i = np.arange(1, len(x) + 1); lo = np.maximum(0, i - w)
    return (c[i] - c[lo]) / (i - lo)


def load(res):
    S = np.load(os.path.join(res, 'states.npy')).astype(np.float32)
    tr = {}; cache = {}
    for l in open(os.path.join(res, 'traces.jsonl')):
        r = json.loads(l); n = r['nc']
        if n == 0: continue
        ok = np.zeros(n)
        for t, a in enumerate(r['ans']):
            if a is None: continue
            key = (r['id'], a)
            if key not in cache: cache[key] = grade_answer('\\boxed{' + a + '}', Q[r['id']]['answer'], Q[r['id']]['grader']).correct
            ok[t] = cache[key]
        lp, ent = np.array(r['lp']), np.array(r['ent']); alp = np.array([x if x is not None else -5 for x in r['alp']])
        same = np.zeros(n); run = 0
        for t in range(n):
            run = run + 1 if t > 0 and r['ans'][t] is not None and r['ans'][t] == r['ans'][t - 1] else 0; same[t] = run
        pos = np.arange(1, n + 1) / 512
        free = np.hstack([S[r['h0']:r['h0'] + n].reshape(n, -1), np.c_[pos, lp, ent, roll(lp, 16), roll(ent, 16), roll(lp, 64), roll(ent, 64),
                                                                     np.full(n, r['k'])]])
        ansf = np.c_[alp, np.exp(alp), np.minimum(same, 256) / 64, (same == 0).astype(float), np.array([a is None for a in r['ans']], float)]
        tr[(r['id'], r['k'])] = dict(n=n, ok=ok, an=np.array(r['an'], float), free=free, ans=np.hstack([free, ansf]), answers=r['ans'],
                                     alp=alp, same=same)
    return tr


class QModel:
    def __init__(self, traces, keys, feat, lam, D, iters=3, base=None):
        self.feat, self.lam, self.D = feat, lam, D
        if base is None:
            XA = np.vstack([traces[k][feat] for k in keys]); sc = StandardScaler().fit(XA)
            y = np.concatenate([traces[k]['ok'] for k in keys])
            idx = np.random.RandomState(0).permutation(len(y))[:60000]
            ps = LogisticRegression(C=0.05, max_iter=1000).fit(sc.transform(XA[idx]), y[idx])
            base = (sc, ps, {})
        self.sc, self.ps, self.zc = base; self.base = base
        self.Z = {k: self.z(traces, k) for k in keys}
        self.cont = None; self.rest = None; self.qcache = {}
        for _ in range(iters):
            Xc, yc, Xr, yr = [], [], [], []
            for k in keys:
                if k[1] != 0: continue
                kb = (k[0], 1)
                if kb not in traces: continue
                vb = self.value_greedy(traces, kb, self.Z[kb], train=True)
                p0 = self.points(traces[kb]['n'])[0]; vb0 = vb[p0] - lam * (p0 + 1) / 1024
                va = self.value_greedy(traces, k, self.Z[k], train=True, rest_val=vb0)
                for kk, v in ((k, va), (kb, vb)):
                    pts = self.points(traces[kk]['n'])
                    for a, b in zip(pts[:-1], pts[1:]):
                        Xc.append(self.Z[kk][a]); yc.append(v[b] - lam * (b - a) / 1024)
                for a in self.points(traces[k]['n']):
                    Xr.append(self.Z[k][a]); yr.append(vb0)
            self.cont = Ridge(alpha=10.0).fit(np.array(Xc), np.array(yc)); self.rest = Ridge(alpha=10.0).fit(np.array(Xr), np.array(yr))
        self.qcache = {}

    def z(self, traces, k):
        if k not in self.zc:
            Z = self.sc.transform(traces[k][self.feat]); self.zc[k] = (Z, self.ps.predict_proba(Z)[:, 1])
        return self.zc[k][0]

    def points(self, n):
        pts = list(range(self.D - 1, n, self.D))
        if not pts or pts[-1] != n - 1: pts.append(n - 1)
        return pts

    def qvals(self, tr, Z, on_a):
        p = next((v[1] for v in self.zc.values() if v[0] is Z), None)
        if p is None: p = self.ps.predict_proba(Z)[:, 1]
        # the decision reads the last 16 tokens' estimates (free information); a single noisy token cannot trigger a stop
        pst = roll(p, SMOOTH) - self.lam * tr['an'] / 1024
        qc = roll(self.cont.predict(Z), SMOOTH) if self.cont is not None else np.full(len(Z), -1e9)
        qr = roll(self.rest.predict(Z), SMOOTH) if (self.rest is not None and on_a) else np.full(len(Z), -1e9)
        return pst, qc, qr

    def value_greedy(self, traces, k, Z, train=False, rest_val=None):
        """Realised value (ok - lam*answer_tokens - lam*future thinking) at each decision point under the greedy policy."""
        tr = traces[k]; pts = self.points(tr['n']); pst, qc, qr = self.qvals(tr, Z, k[1] == 0 and rest_val is not None)
        v = np.zeros(tr['n'])
        nxt = None
        for a in reversed(pts):
            stop = tr['ok'][a] - self.lam * tr['an'][a] / 1024
            choices = [(pst[a], stop)]
            if rest_val is not None and self.rest is not None: choices.append((qr[a], rest_val))
            if nxt is not None:   # policy iteration starts from "think to the end" (no continuation model yet)
                choices.append((qc[a] if self.cont is not None else 1e9, v[nxt] - self.lam * (nxt - a) / 1024))
            v[a] = max(choices, key=lambda c: c[0])[1]
            nxt = a
        return v


def run_policy(m, traces, q, tau=None, delta=0.0):
    """Exact expected (accuracy, generated tokens) for question q. tau=None -> greedy; else softmax(Q/tau)."""
    ka, kb = (q, 0), (q, 1)
    def walk(k, allow_rest, start_tokens):
        tr = traces[k]; pts = m.points(tr['n'])
        ck = (k, allow_rest)
        if ck not in m.qcache: m.qcache[ck] = m.qvals(tr, m.z(traces, k), allow_rest)
        pst, qc, qr = m.qcache[ck]
        reach, acc, tok, rest_mass, rest_tok = 1.0, 0.0, 0.0, 0.0, 0.0
        for i, a in enumerate(pts):
            last = i == len(pts) - 1
            qs = [pst[a] - (0 if last else delta)] + ([qr[a]] if allow_rest else []) + ([] if last else [qc[a]])
            if tau is None:
                pr = np.zeros(len(qs)); pr[int(np.argmax(qs))] = 1
            else:
                z = np.array(qs) / tau; z -= z.max(); pr = np.exp(z) / np.exp(z).sum()
            ps_, pr_ = pr[0], (pr[1] if allow_rest else 0.0)
            acc += reach * ps_ * tr['ok'][a]; tok += reach * ps_ * (start_tokens + a + 1 + tr['an'][a])
            rest_mass += reach * pr_; rest_tok += reach * pr_ * (start_tokens + a + 1)
            reach *= (1 - ps_ - pr_)
            if reach < 1e-9: break
        return acc, tok, rest_mass, rest_tok
    acc, tok, rm, rt = walk(ka, kb in traces, 0)
    if rm > 0:
        ab, tb, _, _ = walk(kb, False, 0)
        acc += rm * ab; tok += rt + rm * tb
    return acc, tok


def baselines(traces, qs):
    out = {}
    def single(rule):
        a = t = 0
        for q in qs:
            tr = traces[(q, 0)]; n = tr['n']; s = next((i for i in range(n) if rule(tr, i)), n - 1)
            a += tr['ok'][s]; t += s + 1 + tr['an'][s]
        return a / len(qs), t / len(qs)
    for T in (16, 32, 48, 64, 96, 128, 192, 256, 320, 384, 448, 512):
        out[('fixed', T)] = single(lambda tr, i, T=T: i + 1 >= T)
    for r in (8, 16, 32, 64, 128):
        out[('dynasor', r)] = single(lambda tr, i, r=r: tr['answers'][i] is not None and tr['same'][i] >= r)
    for g in (0.5, 0.7, 0.8, 0.9, 0.95, 0.99):
        out[('deer', g)] = single(lambda tr, i, g=g: np.exp(tr['alp'][i]) >= g and i >= 8)
    return out


def main():
    res, outp = sys.argv[1], sys.argv[2]
    traces = load(res)
    qs = sorted({q for q, k in traces if (q, 0) in traces and (q, 1) in traces})
    F = {f: [q for q in qs if fold(q) == f] for f in (0, 1)}
    stats = dict(questions=len(qs), tokens=int(sum(traces[(q, k)]['n'] for q in qs for k in (0, 1))),
                 acc_end_A=float(np.mean([traces[(q, 0)]['ok'][-1] for q in qs])),
                 acc_any_token_A=float(np.mean([traces[(q, 0)]['ok'].max() for q in qs])),
                 acc_end_B=float(np.mean([traces[(q, 1)]['ok'][-1] for q in qs])))
    print(json.dumps(stats), flush=True)
    rows = []   # (method, cfg, fold_eval, acc, tok, train_acc, train_tok)
    for f in (0, 1):
        tr_q, te_q = F[1 - f], F[f]
        keys = [(q, k) for q in tr_q for k in (0, 1)]
        bl_tr, bl_te = baselines(traces, tr_q), baselines(traces, te_q)
        for c in bl_te: rows.append((c[0], str(c[1:]), f, *bl_te[c], *bl_tr[c]))
        # probe threshold (myopic), per token, trace A only
        m0 = QModel(traces, keys, 'free', 0.0, 1, iters=0)
        for th in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
            def thr(qq):
                a = t = 0
                for q in qq:
                    tr = traces[(q, 0)]; m0.z(traces, (q, 0)); p = m0.zc[(q, 0)][1]
                    s = next((i for i in range(tr['n']) if p[i] >= th), tr['n'] - 1); a += tr['ok'][s]; t += s + 1 + tr['an'][s]
                return a / len(qq), t / len(qq)
            rows.append(('probe', str(th), f, *thr(te_q), *thr(tr_q)))
        for feat in ('free', 'ans'):
            base = QModel(traces, keys, feat, 0.0, 1, iters=0).base
            for D in GRAN:
                for lam in LAMS:
                    m = QModel(traces, keys, feat, lam, D, base=base)
                    for tau in [None] + TAUS:
                        if tau is not None and D != 1 and D != 16: continue
                        for delta in MARGINS:
                            ev = lambda qq: tuple(np.mean([run_policy(m, traces, q, tau, delta) for q in qq], 0))
                            name = f"Q-{feat}-{'greedy' if tau is None else 'softmax'}"
                            rows.append((name, str((D, lam, tau, delta)), f, *ev(te_q), *ev(tr_q)))
                print(f, feat, D, flush=True)
    # nested: per method family (and per D for the Q policies) pick the config on the training half within budget
    fam = {}
    for r in rows:
        key = r[0] if not r[0].startswith('Q-') else r[0] + f"-D{eval(r[1])[0]}"
        fam.setdefault(key, []).append(r)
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
    json.dump(dict(stats=stats, nested=nested, rows=[list(map(lambda x: x if not isinstance(x, np.floating) else float(x), r)) for r in rows]),
              open(outp, 'w'), indent=1, default=float)
    names = sorted(nested)
    for B in BUD:
        print(B, ' | '.join(f"{n}={nested[n][B]['acc']:.1f}@{nested[n][B]['tok']:.0f}" for n in names if B in nested[n]))


if __name__ == '__main__':
    main()
