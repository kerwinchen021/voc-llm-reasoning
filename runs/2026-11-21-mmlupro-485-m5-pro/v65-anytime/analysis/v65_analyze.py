"""v65 anytime VoC: offline simulation of controllers on one set of traces (preregistered in PREREGISTRATION.md).

Inputs: RES/<model>/batches/*.jsonl + *_check.npy + *_wu.npy, RES/<model>/meta.json. Grades every short answer and write-up,
fits cross-fitted hidden-state probes (checks and write-ups separately), then simulates, with incremental token costs:
  fixed     : single trace write-up at cap w; majority vote of m traces at cap w; short answer at fixed thinking c
  dynasor   : one trace, check every D, stop when the last r checks agree (commit the short answer)
  deer      : one trace, check every D, stop when exp(mean token log-prob) of the short answer >= g
  probe     : one trace, check every D, stop when the check probe p >= theta (Zhang et al. 2025 / LYNX style)
  deepconf  : traces one by one to cap w, confidence-weighted vote (end-check token confidence), stop at weighted margin
  vocs      : VoC-S on the same data (write-up at 128, then 256/512 on the SAME trace, then new traces), probe-weighted vote
  voca      : anytime VoC (ours): per trace check every D; stop the trace when p >= theta; abandon it (new trace at T=0.6)
              when the learned continue-value q < rho; otherwise keep thinking; probe-weighted vote across traces; stop the
              question at weighted margin >= tau or M traces
Configurations are chosen per token budget on one half of the questions and scored on the other half (both directions).
Usage: python v65_analyze.py RES_DIR MODEL_TAG OUT_JSON"""
import json, os, sys, glob, hashlib, itertools
from collections import defaultdict
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.expanduser('~/w/grader')); from voc_baseline.grading import grade_answer
Q = {json.loads(l)['id']: json.loads(l) for f in ('cohort477.jsonl', 'cohort623.jsonl') for l in open(os.path.expanduser(f'~/w/{f}'))}
BUDGETS = [int(x) for x in os.environ.get('BUDGETS', '300 450 600 800 1000 1500 2000 3000').split()]


def ok(q, a):
    return a is not None and grade_answer('\\boxed{' + a + '}', Q[q]['answer'], Q[q]['grader']).correct


def fold(q):
    return int(hashlib.sha256(('v65-fold/' + q).encode()).hexdigest(), 16) % 2


def load(res, tag):
    d = os.path.join(res, tag); meta = json.load(open(os.path.join(d, 'meta.json')))
    T, CH, WU = {}, [], []
    off_c = off_w = 0
    for f in sorted(glob.glob(os.path.join(d, 'batches', '*.jsonl'))):
        ch = np.load(f[:-6] + '_check.npy'); wu = np.load(f[:-6] + '_wu.npy')
        for l in open(f):
            r = json.loads(l)
            if r['k'] > int(os.environ.get('KMAX', 99)): continue
            for c in r['checks']: c['h'] += off_c; c['ok'] = ok(r['id'], c['ans'])
            for w in r['writeups']:
                w['h'] += off_w; w['ans'] = w['boxed'] if w['boxed'] is not None else w['forced']; w['ok'] = ok(r['id'], w['ans'])
            T[(r['id'], r['k'])] = r
        CH.append(ch); WU.append(wu); off_c += len(ch); off_w += len(wu)
    return meta, T, np.concatenate(CH), np.concatenate(WU)


def probe(X, y, groups, extra=None, k=48, folds=5):
    """Cross-fitted P(correct) by question folds; scaler/PCA fit on <= 40k training rows, transforms in chunks (memory)."""
    p = np.zeros(len(y)); g = np.array([int(hashlib.sha256(('v65-probe/' + q).encode()).hexdigest(), 16) % folds for q in groups])
    Xf = X.reshape(len(X), -1)
    rng = np.random.RandomState(0)
    def Z(idx, sc, pca):
        out = []
        for i in range(0, len(idx), 20000):
            part = idx[i:i + 20000]
            z = pca.transform(sc.transform(Xf[part].astype(np.float32)))
            out.append(np.hstack([z] + ([extra[part]] if extra is not None else [])))
        return np.vstack(out)
    for f in range(folds):
        tr = np.where(g != f)[0]; te = np.where(g == f)[0]
        fit = tr if len(tr) <= 40000 else rng.choice(tr, 40000, replace=False)
        sc = StandardScaler().fit(Xf[fit].astype(np.float32)); pca = PCA(min(k, Xf.shape[1]), random_state=0).fit(sc.transform(Xf[fit].astype(np.float32)))
        lr = LogisticRegression(C=0.1, max_iter=2000).fit(Z(fit, sc, pca), y[fit]); p[te] = lr.predict_proba(Z(te, sc, pca))[:, 1]
    return p


def auc(p, y):
    o = np.argsort(p); r = np.empty(len(p)); r[o] = np.arange(1, len(p) + 1); n1 = y.sum(); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / max(1, n1 * n0))


def main():
    res, tag, out = sys.argv[1], sys.argv[2], sys.argv[3]
    meta, TR, CH, WU = load(res, tag)
    ci, wi = meta['close_tokens'], meta['forced_prefix_tokens']
    check_cost = lambda c: ci + meta['induce_tokens'] + c['n']
    # probes
    crow = [(q, k, c) for (q, k), r in TR.items() for c in r['checks']]
    wrow = [(q, k, w) for (q, k), r in TR.items() for w in r['writeups']]
    yc = np.array([c['ok'] for _, _, c in crow], int); yw = np.array([w['ok'] for _, _, w in wrow], int)
    hc = np.array([c['h'] for _, _, c in crow]); hw = np.array([w['h'] for _, _, w in wrow])
    pc = probe(CH[hc], yc, [q for q, _, _ in crow], extra=np.array([[c['c'] / 512] for _, _, c in crow]))
    pw = probe(WU[hw], yw, [q for q, _, _ in wrow], extra=np.array([[w['eff'] / 512] for _, _, w in wrow]))
    for (q, k, c), p in zip(crow, pc): c['p'] = float(p)
    for (q, k, w), p in zip(wrow, pw): w['p'] = float(p)
    # continue value: P(the trace's final write-up (cap 512) is right | check state at c), cross-fitted
    fin = {key: max(r['writeups'], key=lambda w: w['eff'])['ok'] for key, r in TR.items()}
    yq = np.array([fin[(q, k)] for q, k, _ in crow], int)
    qc = probe(CH[hc], yq, [q for q, _, _ in crow], extra=np.array([[c['c'] / 512, c['p']] for _, _, c in crow]))
    for (q, k, c), v in zip(crow, qc): c['q'] = float(v)
    stats = dict(check_auc=auc(pc, yc), writeup_auc=auc(pw, yw), cont_auc=auc(qc, yq), n_checks=len(crow), n_writeups=len(wrow),
                 check_acc=float(yc.mean()), writeup_acc=float(yw.mean()))
    qs = sorted({q for q, _ in TR}); K = max(k for _, k in TR) + 1

    def tr(q, k): return TR[(q, k)]

    def wu_at(r, cap):
        return next(w for w in r['writeups'] if cap in w['caps'])

    # ---- policies: each returns {q: (ok, tokens)} given a config ----
    def fixed_single(cap):
        out = {}
        for q in qs:
            r = tr(q, 0); w = wu_at(r, cap); out[q] = (w['ok'], w['eff'] + ci + w['n'] + w['forced_n'])
        return out

    def fixed_vote(cap, m):
        out = {}
        for q in qs:
            votes, cost = defaultdict(int), 0
            for k in range(m):
                r = tr(q, k); w = wu_at(r, cap); cost += w['eff'] + ci + w['n'] + w['forced_n']
                if w['ans'] is not None: votes[w['ans']] += 1
            a = max(votes, key=votes.get) if votes else None; out[q] = (ok(q, a), cost)
        return out

    def checks_every(r, D):
        return [c for c in r['checks'] if c['c'] % D == 0 or c['end']]

    def single_trace_stop(rule, D):
        out = {}
        for q in qs:
            r = tr(q, 0); cost, prev, hit = 0, [], None
            for c in checks_every(r, D):
                cost = c['c'] + 0  # thinking so far
                prev.append(c); cost_checks = sum(check_cost(x) for x in prev)
                if rule(prev) or c['end']:
                    hit = c; break
            if hit is None: hit = prev[-1]
            out[q] = (hit['ok'], hit['c'] + sum(check_cost(x) for x in prev))
        return out

    def dynasor(D, rr):
        return single_trace_stop(lambda prev: len(prev) >= rr and prev[-1]['ans'] is not None and len({x['ans'] for x in prev[-rr:]}) == 1, D)

    def deer(D, g):
        return single_trace_stop(lambda prev: prev[-1]['lp_mean'] is not None and np.exp(prev[-1]['lp_mean']) >= g, D)

    def probe_stop(D, th):
        return single_trace_stop(lambda prev: prev[-1]['p'] >= th, D)

    def deepconf(cap, M, tau):
        out = {}
        for q in qs:
            sc, cost = defaultdict(float), 0
            for k in range(M):
                r = tr(q, k); w = wu_at(r, cap); cost += w['eff'] + ci + w['n'] + w['forced_n']
                endc = [c for c in r['checks'] if c['c'] == w['eff']]
                conf = np.exp(endc[0]['lp_mean']) if endc and endc[0]['lp_mean'] is not None else 0.5
                if w['ans'] is not None: sc[w['ans']] += conf
                s = sorted(sc.values(), reverse=True) + [0, 0]
                if k >= 1 and s[0] - s[1] >= tau: break
            a = max(sc, key=sc.get) if sc else None; out[q] = (ok(q, a), cost)
        return out

    def vocs(ladder, theta, tau, M):
        """ladder: caps on trace 0 (continued on the same trace), then new traces at T=0.6 written up at ladder[-1]."""
        out = {}
        for q in qs:
            sc, cost, n, used = defaultdict(float), 0, 0, 0
            r0 = tr(q, 0)
            steps = [(0, cap) for cap in ladder] + [(k, ladder[-1]) for k in range(1, K)]
            for i, (k, cap) in enumerate(steps[:M]):
                r = tr(q, k); w = wu_at(r, cap)
                think = w['eff'] - (used if k == 0 else 0)  # same trace: pay only the new thinking
                if k == 0: used = w['eff']
                cost += max(0, think) + ci + w['n'] + w['forced_n']
                if w['ans'] is not None: sc[w['ans']] += w['p']
                s = sorted(sc.values(), reverse=True) + [0, 0]
                if i == 0 and w['p'] >= theta: break
                if i >= 1 and s[0] - s[1] >= tau: break
            a = max(sc, key=sc.get) if sc else None; out[q] = (ok(q, a), cost)
        return out

    def voca(D, theta, rho, tau, M, cap_final):
        out = {}
        for q in qs:
            sc, cost = defaultdict(float), 0
            for k in range(min(M, K)):
                r = tr(q, k); prev = []; got = None
                for c in checks_every(r, D):
                    prev.append(c)
                    if c['p'] >= theta or c['end']: got = ('check', c); break
                    if c['q'] < rho: got = ('abandon', c); break
                    if c['c'] >= cap_final: got = ('cap', c); break
                c = got[1]
                cost += c['c'] + sum(check_cost(x) for x in prev)
                if got[0] != 'abandon' and c['ans'] is not None: sc[c['ans']] += c['p']
                s = sorted(sc.values(), reverse=True) + [0, 0]
                if s[0] - s[1] >= tau: break
            a = max(sc, key=sc.get) if sc else None; out[q] = (ok(q, a), cost)
        return out

    grids = {
        'fixed': [('single', c) for c in (128, 256, 512)] + [('vote', c, m) for c in (128, 256, 512) for m in (2, 3, 4, 5, 6) if m <= K],
        'dynasor': [(D, rr) for D in (32, 64, 128) for rr in (2, 3)],
        'deer': [(D, g) for D in (32, 64, 128) for g in (0.8, 0.9, 0.95, 0.99)],
        'probe': [(D, th) for D in (32, 64, 128) for th in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9)],
        'deepconf': [(c, M, tau) for c in (128, 256, 512) for M in (2, 3, 4, 6) if M <= K for tau in (0.5, 1.0, 2.0)],
        'vocs': [(lad, th, tau, M) for lad in ((128, 512), (128, 256, 512), (256, 512)) for th in (0.4, 0.5, 0.6, 0.7, 0.8, 1.01)
                 for tau in (0.3, 0.6, 1.0, 1.5) for M in (2, 3, 4, 6)],
        'voca': [(D, th, rho, tau, M, cf) for D in (32, 64, 128) for th in (0.5, 0.6, 0.7, 0.8, 0.9) for rho in (0.0, 0.1, 0.2, 0.3)
                 for tau in (0.3, 0.6, 1.0) for M in (1, 2, 3, 4, 6) for cf in (256, 512)],
    }
    runner = {'fixed': lambda c: fixed_single(c[1]) if c[0] == 'single' else fixed_vote(c[1], c[2]), 'dynasor': lambda c: dynasor(*c),
              'deer': lambda c: deer(*c), 'probe': lambda c: probe_stop(*c), 'deepconf': lambda c: deepconf(*c),
              'vocs': lambda c: vocs(*c), 'voca': lambda c: voca(*c)}
    table = {}
    for name, grid in grids.items():
        table[name] = []
        for cfg in grid:
            o = runner[name](cfg)
            per = [[(o[q][0], o[q][1]) for q in qs if fold(q) == f] for f in (0, 1)]
            table[name].append((cfg, [(float(np.mean([a for a, _ in p])), float(np.mean([t for _, t in p]))) for p in per]))
        print(name, len(grid), flush=True)
    # nested: choose on fold f the best config within budget, score on 1-f
    nested = {}
    for name, rows in table.items():
        nested[name] = {}
        for B in BUDGETS:
            res_b = []
            for f in (0, 1):
                ok_rows = [(cfg, s) for cfg, s in rows if s[f][1] <= B]
                if not ok_rows: res_b = None; break
                cfg, s = max(ok_rows, key=lambda t: t[1][f][0])
                res_b.append((str(cfg), s[1 - f][0], s[1 - f][1]))
            if res_b: nested[name][B] = dict(acc=100 * np.mean([x[1] for x in res_b]), tok=np.mean([x[2] for x in res_b]),
                                             cfg=[x[0] for x in res_b])
    json.dump(dict(stats=stats, nested=nested, table={k: [(str(c), s) for c, s in v] for k, v in table.items()}),
              open(out, 'w'), indent=1, default=float)
    print(json.dumps(stats))
    for B in BUDGETS:
        print(B, ' '.join(f"{n}={nested[n][B]['acc']:.1f}@{nested[n][B]['tok']:.0f}" if B in nested[n] else f"{n}=-" for n in nested))


if __name__ == '__main__':
    main()
