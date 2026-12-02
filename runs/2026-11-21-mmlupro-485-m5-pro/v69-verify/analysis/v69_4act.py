"""v69: FOUR actions with Original70-style VERIFY (arithmetic checker feedback, then keep writing to the end).
Based on v68b: at every answer token (STOP / CONTINUE / VERIFY / RESTART) inside the v60 answer.
At answer token t of a v60 row (prefix thinking already paid):
  STOP     : append v60's nudge and write \\boxed{...} now           -> (ok_t, cost = prefix + t + an_t)
  CONTINUE : write the next answer token                              -> state t+1
  VERIFY   : write the trial \\boxed{...} (an_t tokens, paid), read its confidence (mean log-prob alp_t) and decide:
             ACCEPT it (same outcome as STOP) or keep writing (state t+1, the an_t trial tokens stay paid)
  RESTART  : drop this attempt (prefix + t tokens stay paid) and start a fresh v60 attempt = the same question's v60 row of
             the next seed (new 64-token thinking prefix + answer), run with the no-restart policy (at most one restart)
Small networks per fold (decision compute is free): stop head p(ok_t | x_t) (logistic), accept head p(ok_t | x_t, alp_t, p_t)
(logistic, used after VERIFY), and ridge Q heads for CONTINUE / VERIFY / RESTART fitted by fitted-Q iteration on value
ok - lam * tokens / 1024. Policies: argmax over the 4 Q values; softmax(Q / tau) sampling; learned gate w(x) mixing argmax and
sampling (exact gradient). Exact expectations; cross-fitted by question; lam / policy chosen on the training half only.
Usage: python v68_4act.py RES_DIR LB_PERQ_JSON OUT_JSON"""
import json, os, sys, time, hashlib
import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
sys.argv_saved = list(sys.argv)
import importlib.util
spec = importlib.util.spec_from_file_location('p', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'v68_policy.py'))
P0 = importlib.util.module_from_spec(spec); spec.loader.exec_module(P0)
LAMS = [float(x) for x in os.environ.get('LAMS', '0 0.05 0.1 0.2 0.4').split()]
TAUS = [0.01, 0.03]
DELTAS = [float(x) for x in os.environ.get('DELTAS', '0 0.03 0.1 0.3').split()]
MARGIN = float(os.environ.get('MARGIN', 0.5))
SEEDS = [103303, 103307, 103311, 103313]


class Pad:
    """Rows as padded (R, L) arrays; point t < n is a decision point, t = n is v60's own outcome."""
    def __init__(self, rows, partner_idx):
        self.rows = rows; R = len(rows); self.n = np.array([r['n'] for r in rows]); L = int(self.n.max()) + 1; self.L = L
        self.valid = np.arange(L)[None, :] <= self.n[:, None]; self.term = np.arange(L)[None, :] == self.n[:, None]
        self.dec = self.valid & ~self.term
        def pad(key, fill=0.0):
            A = np.full((R, L), fill, float)
            for i, r in enumerate(rows): v = r[key]; A[i, :len(v)] = v
            return A
        self.ok, self.cost, self.an, self.alp = pad('ok'), pad('cost'), pad('an'), pad('alp', -5.0)
        self.pre = np.array([r['prefix'] for r in rows], float)
        self.vok = np.zeros((R, L)); self.vcost = np.full((R, L), 1e6); self.vav = np.zeros((R, L), bool); self.vvalid = np.zeros((R, L))
        for i, r in enumerate(rows):
            for (t, ok_, c_, valid) in r.get('vev', []):
                if t < r['n']: self.vok[i, t] = ok_; self.vcost[i, t] = c_; self.vav[i, t] = True; self.vvalid[i, t] = valid
        self.t = np.broadcast_to(np.arange(L)[None, :], (R, L)).astype(float)
        self.partner = partner_idx  # index into the same Pad, -1 if none
        self.ix = np.nonzero(self.dec)

    def flat(self, A): return A[self.ix]

    def unflat(self, v, fill=0.0):
        A = np.full((len(self.rows), self.L), fill, float); A[self.ix] = v; return A


def roll_pad(A, valid, w=P0.W):
    c = np.cumsum(np.where(valid, A, 0.0), 1); L = c.shape[1]
    prev = np.zeros_like(c); prev[:, w:] = c[:, :-w]
    den = np.minimum(np.arange(1, L + 1), w)[None, :]
    return (c - prev) / den


def evaluate(B, pi, alpha, restart_val):
    """Exact expectations. pi: (R, L, 4) action probs [S, C, V, R] at decision points; alpha: (R, L) accept prob after VERIFY;
    restart_val: (R, 2) expected (ok, cost) of the partner attempt. Returns per-row expected ok, cost and action usage."""
    R, L = B.ok.shape; Eo = np.zeros((R, L + 1)); Ec = np.zeros((R, L + 1)); reach = np.zeros((R, L)); use = np.zeros((R, 4))
    for t in range(L - 1, -1, -1):
        term = B.term[:, t]; dec = B.dec[:, t]
        ps, pc, pv, pr = (pi[:, t, k] for k in range(4)); a = alpha[:, t]
        eo = ps * B.ok[:, t] + pc * Eo[:, t + 1] + pv * B.vok[:, t] + pr * restart_val[:, 0]
        ec = ps * B.cost[:, t] + pc * Ec[:, t + 1] + pv * B.vcost[:, t] + pr * (B.pre + t + restart_val[:, 1])
        Eo[:, t] = np.where(term, B.ok[:, t], np.where(dec, eo, 0)); Ec[:, t] = np.where(term, B.cost[:, t], np.where(dec, ec, 0))
    reach[:, 0] = 1.0
    for t in range(1, L):
        mv = pi[:, t - 1, 1]
        reach[:, t] = reach[:, t - 1] * np.where(B.dec[:, t - 1], mv, 0)
    for k in range(4): use[:, k] = (reach * np.where(B.dec, pi[:, :, k], 0)).sum(1)
    return Eo[:, 0], Ec[:, 0], use, Eo, Ec, reach


class Model:
    def __init__(self, rows):
        Xall = np.vstack([r['X'] for r in rows]).astype(np.float32); self.sc = StandardScaler(copy=False).fit(Xall)
        y = np.concatenate([r['ok'][:-1] for r in rows]); Z = self.sc.transform(Xall).astype(np.float32, copy=False); del Xall
        idx = np.random.RandomState(0).permutation(len(y))[:150000]
        self.ps = LogisticRegression(C=0.05, max_iter=2000).fit(Z[idx], y[idx])
        p = self.ps.predict_proba(Z)[:, 1]; alp = np.concatenate([r['alp'] for r in rows])
        A = np.c_[Z, p, alp, alp * p].astype(np.float32)
        self.acc = LogisticRegression(C=0.05, max_iter=2000).fit(A[idx], y[idx])
        self.an_mean = float(np.mean(np.concatenate([r['an'] for r in rows])))

    def feats(self, B):
        Z = np.vstack([r['X'] for r in B.rows]).astype(np.float32); Z = self.sc.transform(Z).astype(np.float32, copy=False)
        P = B.unflat(self.ps.predict_proba(Z)[:, 1]); P = roll_pad(P, B.dec)
        alp = B.flat(B.alp); A = np.c_[Z, B.flat(P), alp, alp * B.flat(P)].astype(np.float32)
        Pacc = B.unflat(self.acc.predict_proba(A)[:, 1])
        return Z, P, Pacc


def partners(rows):
    by = {}
    for i, r in enumerate(rows): by.setdefault((r['key'][0], r['key'][1]), {})[r['key'][2]] = i
    out = np.full(len(rows), -1)
    for i, r in enumerate(rows):
        d = by[(r['key'][0], r['key'][1])]; ss = [s for s in SEEDS if s in d]
        if len(ss) > 1: out[i] = d[ss[(ss.index(r['key'][2]) + 1) % len(ss)]]
    return out


def actions_greedy(Q, allowed):
    Qm = np.where(allowed[None, None, :], Q, -1e9); a = Qm.argmax(-1)
    return np.eye(4)[a]


def softmax(Q, allowed, tau):
    Qm = np.where(allowed[None, None, :], Q, -1e9) / tau; Qm -= Qm.max(-1, keepdims=True); e = np.exp(Qm); return e / e.sum(-1, keepdims=True)


def fit_policies(model, B, lam):
    """One-step policy improvement over v60 ("keep writing to v60's own outcome"), with classifier heads so that the
    competing values are on the same footing: Q_S = p(ok now) - cost, Q_C = p(v60 final ok) - expected cost to the end,
    Q_R = p(fresh attempt ok) - (paid so far + expected fresh cost), Q_V = E[max(accept, keep writing)] after seeing the
    trial answer's confidence (regressed on the pre-VERIFY state). Then: argmax / softmax / learned gate over the 4 values."""
    Zf, P, Pacc = model.feats(B); m = B.dec
    pre_t = (B.pre[:, None] + B.t)
    okF = np.broadcast_to(B.ok[np.arange(len(B.rows)), B.n][:, None], B.ok.shape)
    cF = np.broadcast_to(B.cost[np.arange(len(B.rows)), B.n][:, None], B.ok.shape) - pre_t
    pp = np.maximum(B.partner, 0); has = B.partner >= 0
    okR = np.broadcast_to(np.where(has, B.ok[pp, B.n[pp]], 0.0)[:, None], B.ok.shape)
    cR = np.broadcast_to(np.where(has, B.cost[pp, B.n[pp]], 1e6)[:, None], B.ok.shape)
    alp = B.flat(B.alp); Pf = B.flat(P)
    Y = np.c_[Zf, Pf, alp, alp * Pf].astype(np.float32)
    idx = np.random.RandomState(2).permutation(int(m.sum()))[:150000]
    lr = lambda X, y: LogisticRegression(C=0.05, max_iter=2000).fit(X[idx], y[idx])
    hF = lr(Zf, okF[m]); hFv = lr(Y, okF[m])
    rc = Ridge(alpha=10.0).fit(Zf[idx], cF[m][idx])
    an_m0 = model.an_mean
    def two_act_outcome(Bx, Zx, Px):  # expected (ok, cost) of each row under the 2-action greedy policy (STOP / CONTINUE)
        ptx = Bx.pre[:, None] + Bx.t
        QS2 = Px - lam * (ptx + an_m0) / 1024
        QC2 = roll_pad(Bx.unflat(hF.predict_proba(Zx)[:, 1] - lam * (Bx.flat(ptx) + rc.predict(Zx)) / 1024), Bx.dec)
        pi2 = np.zeros(Bx.ok.shape + (4,)); pi2[..., 0] = QS2 > QC2; pi2[..., 1] = 1 - pi2[..., 0]
        o2, c2, *_ = evaluate(Bx, pi2, np.zeros_like(Bx.ok), np.zeros((len(Bx.rows), 2)))
        pp_ = np.maximum(Bx.partner, 0); h_ = Bx.partner >= 0
        return np.c_[np.where(h_, o2[pp_], 0.0), np.where(h_, c2[pp_], 1e6)]
    rvB = two_act_outcome(B, Zf, P)
    okR = np.broadcast_to(rvB[:, :1], B.ok.shape); cR = np.broadcast_to(rvB[:, 1:], B.ok.shape)
    hR = Ridge(alpha=10.0).fit(Zf[idx], okR[m][idx]); rcR = Ridge(alpha=10.0).fit(Zf[idx], np.minimum(cR[m], 4096)[idx])
    an_m = model.an_mean

    def heads(Bx, Zx, Px, Paccx):
        pt = Bx.pre[:, None] + Bx.t; R_ = len(Bx.rows)
        alpx = Bx.flat(Bx.alp); Yx = np.c_[Zx, Bx.flat(Px), alpx, alpx * Bx.flat(Px)].astype(np.float32)
        sm = lambda v: roll_pad(Bx.unflat(v), Bx.dec)
        QS = Px - lam * (pt + an_m) / 1024
        QC = sm(hF.predict_proba(Zx)[:, 1] - lam * (Bx.flat(pt) + rc.predict(Zx)) / 1024)
        hasx = (Bx.partner >= 0)[:, None]
        QR = np.where(hasx, sm(hR.predict(Zx) - lam * (Bx.flat(pt) + rcR.predict(Zx)) / 1024), -1e9)
        acc_v = Bx.unflat(Paccx[Bx.ix] - lam * Bx.flat(Bx.cost) / 1024)
        cont_v = Bx.unflat(hFv.predict_proba(Yx)[:, 1] - lam * (Bx.flat(pt) + rc.predict(Zx) + alpx * 0 + Bx.flat(Bx.an)) / 1024)
        accept = (acc_v > cont_v).astype(float)
        return QS, QC, QR, acc_v, cont_v, accept
    QS, QC, QR, acc_v, cont_v, al = heads(B, Zf, P, Pacc)
    ev = B.flat(B.vav.astype(float)) > 0
    Xv = np.c_[Zf[ev], B.flat(B.vvalid)[ev]]
    if ev.sum() > 50 and len(set(B.flat(B.vok)[ev])) > 1:
        hVo = LogisticRegression(C=0.05, max_iter=2000).fit(Xv, B.flat(B.vok)[ev])
        hVc = Ridge(alpha=10.0).fit(Xv, (B.flat(B.vcost) - B.flat(B.pre[:, None] + B.t))[ev])
    else:
        hVo = hVc = None

    def qvals(Bx, Zx, Px, Paccx):
        QS, QC, QR, acc_v, cont_v, al = heads(Bx, Zx, Px, Paccx)
        QV = np.full(Bx.ok.shape, -1e9)
        if hVo is not None:
            evx = Bx.flat(Bx.vav.astype(float)) > 0
            if evx.any():
                Xx = np.c_[Zx[evx], Bx.flat(Bx.vvalid)[evx]]; ptx = Bx.flat(Bx.pre[:, None] + Bx.t)[evx]
                v = np.full(len(Zx), -1e9); v[evx] = hVo.predict_proba(Xx)[:, 1] - lam * (ptx + hVc.predict(Xx)) / 1024
                QV = Bx.unflat(v, -1e9)
        return np.stack([QS, QC, QV, QR], -1), np.zeros_like(Bx.ok)

    _rv_cache = {}
    def rv_of(Bx):
        if id(Bx) not in _rv_cache:
            Zx_, Px_, _ = model.feats(Bx) if Bx is not B else (Zf, P, None)
            _rv_cache[id(Bx)] = two_act_outcome(Bx, Zx_, Px_)
        return _rv_cache[id(Bx)]
    val = lambda o, c: o - lam * c / 1024

    def gate_train(allowed, tau=0.01, steps=60):
        Q, al = qvals(B, Zf, P, Pacc); hard = actions_greedy(Q, allowed); soft = softmax(Q, allowed, tau); rv = rv_of(B)
        Zg = np.c_[Zf, np.ones(len(Zf), np.float32)]; g = np.zeros(Zg.shape[1]); m1 = np.zeros_like(g); v1 = np.zeros_like(g)
        for it in range(steps):
            w = B.unflat(1 / (1 + np.exp(-(Zg @ g))))
            pi = w[..., None] * hard + (1 - w[..., None]) * soft
            Eo, Ec, use, EO, EC, reach = evaluate(B, pi, al, rv)
            Vn = val(EO[:, 1:], EC[:, 1:])
            G = np.stack([val(B.ok, B.cost), Vn, np.where(B.vav, val(B.vok, B.vcost), -1e3),
                          val(rv[:, 0], rv[:, 1])[:, None] - lam * (B.pre[:, None] + B.t) / 1024 + 0 * B.t], -1)
            dpi = ((hard - soft) * G).sum(-1) * reach * w * (1 - w)
            grad = (dpi[B.ix] @ Zg) / len(B.rows) - 1e-3 * g
            m1 = .9 * m1 + .1 * grad; v1 = .999 * v1 + .001 * grad * grad; g += .05 * (m1 / (1 - .9 ** (it + 1))) / (np.sqrt(v1 / (1 - .999 ** (it + 1))) + 1e-8)
        return g
    gates = {k: gate_train(a) for k, a in (('4', np.array([1, 1, 1, 1], bool)), ('2', np.array([1, 1, 0, 0], bool)))}

    def make(Bx):
        Zx, Px, Paccx = model.feats(Bx); Q0, al = qvals(Bx, Zx, Px, Paccx)
        W = {k: Bx.unflat(1 / (1 + np.exp(-(np.c_[Zx, np.ones(len(Zx), np.float32)] @ gates[k])))) for k in gates}
        del Zx
        def gen():
            for dl in DELTAS:  # safety margin: VERIFY / RESTART must beat the others by dl (chosen on the training half)
                Q = Q0.copy(); Q[..., 2] -= dl; Q[..., 3] -= dl; sfx = f'|d{dl}'
                for tag, allowed in (('4act', np.array([1, 1, 1, 1], bool)), ('3act-noRESTART', np.array([1, 1, 1, 0], bool)),
                                     ('3act-noVERIFY', np.array([1, 1, 0, 1], bool)), ('2act', np.array([1, 1, 0, 0], bool))):
                    if tag == '2act' and dl != DELTAS[0]: continue
                    yield f'{tag}-greedy|{lam}' + sfx, actions_greedy(Q, allowed), al
                    for tau in TAUS: yield f'{tag}-softmax|{lam}|{tau}' + sfx, softmax(Q, allowed, tau), al
                for k, tag, allowed in (('4', '4act', np.array([1, 1, 1, 1], bool)), ('2', '2act', np.array([1, 1, 0, 0], bool))):
                    if tag == '2act' and dl != DELTAS[0]: continue
                    w = W[k]
                    yield f'{tag}-gate|{lam}' + sfx, w[..., None] * actions_greedy(Q, allowed) + (1 - w[..., None]) * softmax(Q, allowed, 0.01), al
        return gen(), rv_of(Bx)
    return make


def run_grid(train_rows, test_rows):
    model = Model(train_rows)
    Btr = Pad(train_rows, partners(train_rows)); Bte = Pad(test_rows, partners(test_rows))
    res = {}
    # v60 itself
    z = np.zeros((len(test_rows), Bte.L, 4)); z[..., 1] = 1
    o, c, *_ = evaluate(Bte, z, np.zeros_like(Bte.ok), np.zeros((len(test_rows), 2))); res['v60'] = (o, c, np.zeros((len(o), 4)))
    for lam in LAMS:
        make = fit_policies(model, Btr, lam)
        pols, rv = make(Bte)
        for name, pi, al in pols:
            o, c, use, *_ = evaluate(Bte, pi, al, rv); res[name] = (o, c, use); del pi
        del make; import gc; gc.collect()
    return res


def main():
    res_dir, lbp, outp = sys.argv_saved[1:4]
    t0 = time.time(); rows = P0.load(res_dir)
    for r in rows: r['X'] = r['X'].astype(np.float32)
    import ctypes, gc; gc.collect(); ctypes.CDLL('libc.so.6').malloc_trim(0)
    vpath = os.environ.get('VEV')
    if vpath:
        byk = {r['key']: r for r in rows}; nev = 0
        for l in open(vpath):
            e = json.loads(l); k = (e['panel'], e['id'], e['seed'])
            if k not in byk or e['ans'] is None and e['finish'] != 'length': pass
            if k not in byk: continue
            r = byk[k]; q = P0.Q[e['id']]
            ok_ = float(bool(e['ans'])) and float(P0.grade_answer('\\boxed{' + e['ans'] + '}', q['answer'], q['grader']).correct) if e['ans'] else 0.0
            r.setdefault('vev', []).append((e['t'], ok_, r['prefix'] + e['t'] + e['n'] + e.get('repair_n', 0), float(e['valid']))); nev += 1
        print('verify events', nev, flush=True)
    print('rows', len(rows), round(time.time() - t0), flush=True)
    L = json.load(open(lbp))['base_o70_5090']['res']
    O70 = {tuple(k.split('|')[:2]) + (int(k.split('|')[2]),): v for k, v in L.items()}
    rows = [r for r in rows if r['key'] in O70]
    F = {f: [r for r in rows if P0.fold(r['q']) == f] for f in (0, 1)}
    oof, choice = {}, {}
    fams = ['4act-greedy', '4act-softmax', '4act-gate', '3act-noRESTART-greedy', '3act-noVERIFY-greedy', '2act-greedy', '2act-gate']
    folds = [int(x) for x in os.environ.get('FOLDS', '0 1').split()]
    if os.environ.get('MERGE'):
        folds = []
        for fn in os.environ['MERGE'].split():
            d = json.load(open(fn)); choice.update(d['choice'])
            for k, v in d['oof'].items():
                for kk, vv in v.items(): p_, q_, s_ = kk.split('|'); oof.setdefault(k, {})[(p_, q_, int(s_))] = vv
    for f in folds:
        tr, te = F[1 - f], F[f]
        sub = {g: [r for r in tr if P0.fold(r['q'], 'v68-inner/') == g] for g in (0, 1)}
        inner = {}
        for g in (0, 1):
            for k, (o, c, u) in run_grid(sub[1 - g], sub[g]).items():
                a = inner.setdefault(k, [0.0, 0.0, 0]); a[0] += o.sum(); a[1] += c.sum(); a[2] += len(o)
        inner = {k: (100 * v[0] / v[2], v[1] / v[2]) for k, v in inner.items()}
        o70_tr = 100 * np.mean([O70[r['key']][0] for r in tr]); v60_tr = 100 * np.mean([r['ok'][-1] for r in tr])
        ch = {}
        for tn, tgt in (('Original70', o70_tr), ('v60', v60_tr)):
            for fam in fams:
                cand = [(k, v) for k, v in inner.items() if k.split('|')[0] == fam]
                good = [(k, v) for k, v in cand if v[0] >= tgt + MARGIN]
                if good: ch[f'{fam}@{tn}'] = min(good, key=lambda kv: kv[1][1])[0]
                elif cand: ch[f'{fam}@{tn}'] = max(cand, key=lambda kv: (kv[1][0], -kv[1][1]))[0]
        choice[f] = dict(choice=ch, inner={k: [round(v[0], 2), round(v[1], 1)] for k, v in inner.items()}, o70_train=o70_tr, v60_train=v60_tr)
        full = run_grid(tr, te)
        for k, (o, c, u) in full.items():
            for r, a, b, uu in zip(te, o, c, u): oof.setdefault(k, {})[r['key']] = (float(a), float(b), uu.tolist())
        for sel, k in ch.items():
            for r, a, b, uu in zip(te, *full[k]): oof.setdefault('SEL:' + sel, {})[r['key']] = (float(a), float(b), uu.tolist())
        print('fold', f, 'done', round(time.time() - t0), ch, flush=True)
    if len(folds) == 1:
        json.dump(dict(choice=choice, oof={k: {'|'.join(map(str, kk)): v for kk, v in d.items()} for k, d in oof.items()}), open(outp, 'w'), default=float); return
    keys = [r['key'] for r in rows]
    def summ(d):
        ks = [k for k in keys if k in d]
        acc = 100 * np.mean([d[k][0] for k in ks]); tok = np.mean([d[k][1] for k in ks])
        o = 100 * np.mean([O70[k][0] for k in ks]); ot = np.mean([O70[k][1] for k in ks])
        cells = {}
        for k in ks:
            c = cells.setdefault((k[0], k[2]), [0, 0.0, 0.0, 0.0, 0.0]); c[0] += 1; c[1] += d[k][0]; c[2] += O70[k][0]; c[3] += d[k][1]; c[4] += O70[k][1]
        cl = [(100 * (c[1] - c[2]) / c[0], 100 * (1 - c[3] / c[4])) for c in cells.values()]
        use = np.mean([d[k][2] for k in ks], 0).tolist()
        return dict(n=len(ks), acc=acc, tok=tok, o70_acc=o, o70_tok=ot, delta=acc - o, saving=100 * (1 - tok / ot),
                    cells=sum(a >= 0.10 and s >= 50 for a, s in cl), ncells=len(cl), worst=min(a for a, _ in cl), use=use)
    S = {k: summ(v) for k, v in oof.items()}
    json.dump(dict(summary=S, choice=choice, perrow={k: {'|'.join(map(str, kk)): v[:2] for kk, v in d.items()} for k, d in oof.items() if k.startswith('SEL:') or k == 'v60'}),
              open(outp, 'w'), indent=1, default=float)
    for k in sorted(S, key=lambda k: (not k.startswith('SEL:'), S[k]['tok'])):
        s = S[k]
        if k.startswith('SEL:') or k == 'v60':
            print(f"{k:40s} acc {s['acc']:.2f} tok {s['tok']:.0f} | vs O70 {s['delta']:+.2f}pp save {s['saving']:.1f}% cells {s['cells']}/{s['ncells']} | use S/C/V/R {['%.2f' % x for x in s['use']]}")


if __name__ == '__main__':
    main()
