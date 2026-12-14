"""v68: per-token EXIT decisions inside the v60 answer (leaderboard development set, Qwen3-0.6B).
Trajectory = one v60 row (prefix 64 thinking tokens, then the answer v60 wrote). Decision points t = 0..n-1: after t answer
tokens, EXIT (append v60's repair nudge and write \\boxed{...}, <=16 tokens) or CONTINUE writing; point n = v60's own outcome
(its full cascade, cost = v60's generated tokens). Cost of exiting at t = prefix + t + boxed tokens. Decision compute free.
Free state at t: hidden state after t answer tokens (PCA 2x64) + position + rolling log-prob/entropy of the answer so far.
Small networks (per fold): stop head p(correct if exit now | x) (logistic); continuation head (ridge, fitted Q iteration).
Policies: Q-greedy (argmax), Q-softmax (sample from softmax(Q/tau)), Q-gate (learned per-token weight between argmax and
sampling, trained by the exact gradient), PG (directly trained stochastic exit policy, exact gradient; also its argmax).
Selection (the user's goal "slightly higher accuracy, far fewer tokens"): for each target (Original70 on the same rows, v60 on
the same rows) pick, on the training half only (inner 2-fold estimate), the cheapest configuration whose accuracy beats the
target by >= MARGIN; score on the other half; both directions (cross-fitting by question).
Usage: PCADIM=64 python train_eval.py RES_DIR REF_JSON|- OUT_JSON
  RES_DIR  = output of collect_exits.py (shard_*.jsonl / shard_*.npy)
  REF_JSON = per-row results of the reference method (Original70) on the same rows, or '-' to use the base trajectory"""
import json, os, sys, glob, hashlib, time
import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, 'grader')); from voc_baseline.grading import grade_answer
USAGE = 'usage: PCADIM=64 python train_eval.py RES_DIR REF_JSON|- OUT_JSON   (see the module docstring)'


class InputError(SystemExit):
    """Bad input (missing file, wrong format): exits with status 2 and a one-line explanation instead of a traceback."""
    def __init__(self, msg):
        self.msg = f'train_eval.py: error: {msg}'
        print(self.msg, file=sys.stderr, flush=True)
        super().__init__(2)


def _read_jsonl(path):
    out = []
    with open(path) as f:
        for ln, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise InputError(f'{path}:{ln}: not valid JSON ({e.msg})')
    return out


def _load_questions():
    q = {}
    for f in COHORTS:
        p = os.path.join(DATA, f)
        if not os.path.isfile(p):
            raise InputError(f'cohort file not found: {p} (set VOC_DATA / VOC_COHORTS)')
        for r in _read_jsonl(p):
            missing = [k for k in ('id', 'answer', 'grader') if k not in r]
            if missing:
                raise InputError(f'{p}: question {r.get("id", "?")} lacks field(s) {missing}')
            q[r['id']] = r
    return q


def _env_floats(name, default):
    try:
        return [float(x) for x in os.environ.get(name, default).split()]
    except ValueError:
        raise InputError(f'environment variable {name} must be space-separated numbers, got {os.environ.get(name)!r}')


DATA = os.environ.get('VOC_DATA', os.path.join(REPO, 'data'))
COHORTS = os.environ.get('VOC_COHORTS', 'cohort477.jsonl cohort623.jsonl').split()
Q = _load_questions()
LAMS = _env_floats('LAMS', '0 0.05 0.1 0.2 0.4 0.8')
TAUS = [0.01, 0.03]
MARGIN = float(os.environ.get('MARGIN', 0.5))  # pp, safety margin used when choosing on the training half
W = 16


def fold(q, salt='v68-fold/'): return int(hashlib.sha256((salt + q).encode()).hexdigest(), 16) % 2


def roll(x, w):
    c = np.cumsum(np.r_[0, x]); i = np.arange(1, len(x) + 1); lo = np.maximum(0, i - w)
    return (c[i] - c[lo]) / (i - lo)


ROW_FIELDS = ('panel', 'id', 'seed', 'n', 'ans', 'an', 'alp', 'lp', 'ent', 'h0', 'prefix', 'v60_correct', 'v60_cost')


def load(res):
    if not os.path.isdir(res):
        raise InputError(f'RES_DIR not found: {res} (it is the output folder of collect_exits.py)')
    shards = sorted(glob.glob(os.path.join(res, 'shard_*.jsonl')))
    if not shards:
        raise InputError(f'no shard_*.jsonl in {res}; run collect_exits.py first (or check the path)')
    pdim = int(os.environ.get('PCADIM', 64))
    rows = []; cache = {}
    for f in shards:
        if not os.path.isfile(f[:-6] + '.npy'):
            raise InputError(f'{f} has no matching {os.path.basename(f[:-6])}.npy (incomplete copy of RES_DIR?)')
        S = np.load(f[:-6] + '.npy').astype(np.float32)
        if S.ndim != 3 or S.shape[2] < pdim:
            raise InputError(f'{f[:-6]}.npy has shape {S.shape}; expected (positions, layers, >= PCADIM={pdim})')
        for ln, r in enumerate(_read_jsonl(f), 1):
            miss = [k for k in ROW_FIELDS if k not in r]
            if miss:
                raise InputError(f'{f}:{ln}: missing field(s) {miss}')
            if r['id'] not in Q:
                raise InputError(f'{f}:{ln}: question {r["id"]!r} is not in the cohort files {COHORTS} under {DATA}')
            n = r['n']
            if not (len(r['ans']) == len(r['an']) == len(r['alp']) == len(r['lp']) == len(r['ent']) == n):
                raise InputError(f'{f}:{ln}: per-token lists must all have length n={n}')
            if r['h0'] + n > len(S):
                raise InputError(f'{f}:{ln}: hidden-state rows {r["h0"]}..{r["h0"] + n} exceed {f[:-6]}.npy ({len(S)} rows)')
            ok = np.zeros(n + 1); cost = np.zeros(n + 1)
            for t, a in enumerate(r['ans']):
                if a is not None:
                    k = (r['id'], a)
                    if k not in cache: cache[k] = float(grade_answer('\\boxed{' + a + '}', Q[r['id']]['answer'], Q[r['id']]['grader']).correct)
                    ok[t] = cache[k]
                cost[t] = r['prefix'] + t + r['an'][t]
            ok[n] = float(r['v60_correct']); cost[n] = r['v60_cost']
            lp = np.r_[0.0, np.array(r['lp'])[:-1]] if n else np.zeros(0)  # tokens before t
            en = np.r_[0.0, np.array(r['ent'])[:-1]] if n else np.zeros(0)
            st = S[r['h0']:r['h0'] + n][:, :, :int(os.environ.get('PCADIM', 64))].reshape(n, -1)
            pos = np.arange(n) / 512
            X = np.hstack([st, np.c_[pos, roll(lp, 16), roll(en, 16), roll(lp, 64), roll(en, 64), np.full(n, r['prefix'] / 64)]]).astype(np.float32) if n else np.zeros((0, 2 * int(os.environ.get('PCADIM', 64)) + 6), np.float32)
            rows.append(dict(key=(r['panel'], r['id'], r['seed']), q=r['id'], n=n, ok=ok, cost=cost, X=X, an=np.array(r['an'], float),
                             alp=np.array([x if x is not None else -5.0 for x in r['alp']], float), prefix=r['prefix']))
    return rows


class Batch:
    """Concatenated trajectories (points 0..n per row; the last point of each row is the forced terminal)."""
    def __init__(self, rows):
        self.rows = rows; self.len = np.array([r['n'] + 1 for r in rows]); self.start = np.r_[0, np.cumsum(self.len)[:-1]]
        self.N = int(self.len.sum()); self.seg = np.repeat(np.arange(len(rows)), self.len)
        self.term = np.zeros(self.N, bool); self.term[self.start + self.len - 1] = True
        self.ok = np.concatenate([r['ok'] for r in rows]); self.cost = np.concatenate([r['cost'] for r in rows])
        self.pos = np.arange(self.N) - np.repeat(self.start, self.len)

    def segcumsum(self, x, exclusive=False):
        c = np.cumsum(x); base = np.repeat(c[self.start] - x[self.start], self.len)
        out = c - base
        return out - x if exclusive else out

    def rollseg(self, x, w=W):
        c = self.segcumsum(x); lo = np.maximum(self.pos - w, -1)
        prev = np.where(lo >= 0, c[np.arange(self.N) - (self.pos - lo)], 0.0)
        return (c - prev) / (self.pos - np.maximum(lo, -1))

    def weights(self, s):
        s = np.clip(s, 0.0, 1 - 1e-9).copy(); s[self.term] = 1.0
        l = np.log1p(-np.minimum(s, 1 - 1e-12)); l[self.term] = 0.0
        P = np.exp(self.segcumsum(l, exclusive=True))
        return P * s, P, s

    def evaluate(self, s):
        w, _, _ = self.weights(s); n = len(self.rows)
        return float((w * self.ok).sum() / n), float((w * self.cost).sum() / n)

    def per_row(self, s):
        w, _, _ = self.weights(s)
        return np.bincount(self.seg, w * self.ok, len(self.rows)), np.bincount(self.seg, w * self.cost, len(self.rows))

    def value_to_go(self, s, R):
        """V_i = s_i R_i + (1 - s_i) V_{i+1} within each trajectory (terminal: V = R), by a padded backward pass."""
        s = np.clip(s, 0.0, 1.0).copy(); s[self.term] = 1.0
        nr, L = len(self.rows), int(self.len.max())
        if not hasattr(self, '_ix'):
            self._ix = (self.seg, self.pos)
        Sm = np.ones((nr, L)); Rm = np.zeros((nr, L)); Sm[self._ix] = s; Rm[self._ix] = R
        V = np.zeros((nr, L + 1))
        for i in range(L - 1, -1, -1): V[:, i] = Sm[:, i] * Rm[:, i] + (1 - Sm[:, i]) * V[:, i + 1]
        return V[:, :L][self._ix], V[:, 1:L + 1][self._ix]

    def grad_s(self, s, R):
        """dJ/ds_i = P_i (R_i - V_{i+1}) (J = sum_rows E[R]); terminal points get 0."""
        _, P, _ = self.weights(s)
        _, Vn = self.value_to_go(s, R)
        g = P * (R - Vn); g[self.term] = 0.0
        return g


class Model:
    def __init__(self, rows):
        self.B = Batch(rows)
        X = np.vstack([np.vstack([r['X'], np.zeros((1, r['X'].shape[1]))]) for r in rows])
        self.sc = StandardScaler().fit(X[~self.B.term]); self.Z = self.sc.transform(X); self.Z[self.B.term] = 0
        y = self.B.ok[~self.B.term]; idx = np.random.RandomState(0).permutation(len(y))[:120000]
        self.ps = LogisticRegression(C=0.05, max_iter=2000).fit(self.Z[~self.B.term][idx], y[idx])
        self.an = float(np.mean(np.concatenate([r['an'] for r in rows])))

    def apply(self, rows):
        B = Batch(rows)
        X = np.vstack([np.vstack([r['X'], np.zeros((1, r['X'].shape[1]))]) for r in rows])
        Z = self.sc.transform(X); Z[B.term] = 0
        P = B.rollseg(self.ps.predict_proba(Z)[:, 1])
        return B, Z, P

    def qstop(self, B, P, lam):
        return P - lam * (B.cost - np.where(B.term, 0, 0)) / 1024  # exit cost uses the realised position; boxed length ~ constant

    def fit_cont(self, lam, iters=3):
        B, Z = self.B, self.Z; P = B.rollseg(self.ps.predict_proba(Z)[:, 1])
        R = B.ok - lam * B.cost / 1024; qs = P - lam * (B.cost) / 1024
        cont = None; nxt = np.r_[np.arange(1, B.N), B.N - 1]
        for _ in range(iters):
            qc = B.rollseg(cont.predict(Z)) if cont is not None else np.full(B.N, 1e9)
            s = (qs > qc).astype(float)
            _, tgt = B.value_to_go(s, R); m = ~B.term
            idx = np.random.RandomState(1).permutation(int(m.sum()))[:200000]
            cont = Ridge(alpha=10.0).fit(Z[m][idx], tgt[m][idx])
        return cont


def policies(model, lam, train=True):
    """Return dict name -> function(B, Z, P) -> per-point exit probability, trained on the model's rows."""
    B, Z = model.B, model.Z; P = B.rollseg(model.ps.predict_proba(Z)[:, 1])
    cont = model.fit_cont(lam); R = B.ok - lam * B.cost / 1024
    out = {}
    def qq(Bx, Zx, Px): return Px - lam * Bx.cost / 1024, Bx.rollseg(cont.predict(Zx))
    out[f'Q-greedy|{lam}'] = lambda Bx, Zx, Px: (lambda a, b: (a > b).astype(float))(*qq(Bx, Zx, Px))
    for tau in TAUS:
        out[f'Q-softmax|{lam}|{tau}'] = lambda Bx, Zx, Px, tau=tau: (lambda a, b: 1 / (1 + np.exp(-np.clip((a - b) / tau, -50, 50))))(*qq(Bx, Zx, Px))
    # learned gate between argmax and sampling (tau = 0.01)
    tau = 0.01; a, b = qq(B, Z, P); hard = (a > b).astype(float); soft = 1 / (1 + np.exp(-np.clip((a - b) / tau, -50, 50)))
    Zg = np.c_[Z, np.ones(B.N)]; g = np.zeros(Zg.shape[1]); m1 = np.zeros_like(g); v1 = np.zeros_like(g)
    for it in range(80):
        w = 1 / (1 + np.exp(-(Zg @ g))); s = w * hard + (1 - w) * soft
        G = (B.grad_s(s, R) * (hard - soft) * w * (1 - w)) @ Zg / len(B.rows) - 1e-3 * g
        m1 = .9 * m1 + .1 * G; v1 = .999 * v1 + .001 * G * G; g += .025 * (m1 / (1 - .9 ** (it + 1))) / (np.sqrt(v1 / (1 - .999 ** (it + 1))) + 1e-8)
    def fg(Bx, Zx, Px, g=g):
        a, b = qq(Bx, Zx, Px); w = 1 / (1 + np.exp(-(np.c_[Zx, np.ones(Bx.N)] @ g)))
        return w * (a > b) + (1 - w) / (1 + np.exp(-np.clip((a - b) / tau, -50, 50)))
    out[f'Q-gate|{lam}'] = fg
    # PG: directly trained stochastic exit policy
    Xp = np.c_[Z, P, np.ones(B.N)]; th = np.zeros(Xp.shape[1]); th[-1] = -np.log(np.mean(B.len)); m1 = np.zeros_like(th); v1 = np.zeros_like(th)
    for it in range(300):
        s = 1 / (1 + np.exp(-np.clip(Xp @ th, -50, 50)))
        G = (B.grad_s(s, R) * s * (1 - s)) @ Xp / len(B.rows) - 1e-3 * np.r_[th[:-1], 0]
        m1 = .9 * m1 + .1 * G; v1 = .999 * v1 + .001 * G * G; th += .05 * (m1 / (1 - .9 ** (it + 1))) / (np.sqrt(v1 / (1 - .999 ** (it + 1))) + 1e-8)
    out[f'PG-sampled|{lam}'] = lambda Bx, Zx, Px, th=th: 1 / (1 + np.exp(-np.clip(np.c_[Zx, Px, np.ones(Bx.N)] @ th, -50, 50)))
    out[f'PG-greedy|{lam}'] = lambda Bx, Zx, Px, th=th: (np.c_[Zx, Px, np.ones(Bx.N)] @ th > 0).astype(float)
    return out


def rules(B):
    out = {'v60-no-early-exit': np.where(B.term, 1.0, 0.0)}
    for c in (32, 64, 96, 128, 160, 192, 256, 320):
        out[f'fixed-cap|{c}'] = ((B.pos >= c) | B.term).astype(float)
    return out


def grid_eval(train_rows, test_rows):
    """Fit everything on train_rows; return {config: (acc, cost, per-row ok, per-row cost)} on test_rows."""
    model = Model(train_rows); Bt, Zt, Pt = model.apply(test_rows); res = {}
    for name, s in rules(Bt).items():
        ok, c = Bt.per_row(s); res[name] = (ok, c)
    for th in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        ok, c = Bt.per_row((Pt >= th).astype(float)); res[f'probe|{th}'] = (ok, c)
    for lam in LAMS:
        for name, fn in policies(model, lam).items():
            ok, c = Bt.per_row(fn(Bt, Zt, Pt)); res[name] = (ok, c)
    return res


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 3:
        raise InputError(USAGE)
    res_dir, lbp, outp = argv
    if lbp != '-' and not os.path.isfile(lbp):
        raise InputError(f'REF_JSON not found: {lbp} (use - to compare against the base trajectory)')
    if os.path.dirname(os.path.abspath(outp)) and not os.path.isdir(os.path.dirname(os.path.abspath(outp))):
        raise InputError(f'output folder does not exist: {os.path.dirname(os.path.abspath(outp))}')
    t0 = time.time(); rows = load(res_dir); print('rows', len(rows), round(time.time() - t0), flush=True)
    V60 = {r['key']: (r['ok'][-1], r['cost'][-1]) for r in rows}
    if lbp == '-':  # no Original70 run for this model yet: the base trajectory itself is the reference
        O70 = dict(V60)
    else:
        L = json.load(open(lbp)); mid = os.environ.get('VOC_REF', 'base_o70_5090')
        if mid not in L or 'res' not in L[mid]:
            raise InputError(f'{lbp} has no entry {mid!r} with per-row results "res"; available: {sorted(L)[:10]} (set VOC_REF)')
        O70 = {tuple(k.split('|')[:2]) + (int(k.split('|')[2]),): v for k, v in L[mid]['res'].items()}
    rows = [r for r in rows if r['key'] in O70]
    if not rows:
        raise InputError('no row of RES_DIR appears in REF_JSON (keys are "panel|id|seed"); wrong reference file?')
    if len({r['q'] for r in rows}) < 8:
        raise InputError(f'only {len({r["q"] for r in rows})} distinct questions: cross-fitting needs at least 8')
    qs = sorted({r['q'] for r in rows}); F = {f: [r for r in rows if fold(r['q']) == f] for f in (0, 1)}
    oof = {}  # config -> per-row (ok, cost) out of fold
    choice = {}
    for f in (0, 1):
        tr, te = F[1 - f], F[f]
        # inner estimate on the training half (2 sub-folds) for the choice
        sub = {g: [r for r in tr if fold(r['q'], 'v68-inner/') == g] for g in (0, 1)}
        inner = {}
        for g in (0, 1):
            rr = grid_eval(sub[1 - g], sub[g])
            for k, (ok, c) in rr.items():
                a = inner.setdefault(k, [0.0, 0.0, 0]); a[0] += ok.sum(); a[1] += c.sum(); a[2] += len(ok)
        inner = {k: (100 * v[0] / v[2], v[1] / v[2]) for k, v in inner.items()}
        o70_tr = 100 * np.mean([O70[r['key']][0] for r in tr]); v60_tr = 100 * np.mean([r['ok'][-1] for r in tr])
        ch = {}
        for tgt_name, tgt in (('Original70', o70_tr), ('v60', v60_tr)):
            for fam in ('Q-greedy', 'Q-softmax', 'Q-gate', 'PG-sampled', 'PG-greedy', 'probe', 'fixed-cap', 'any-trained'):
                cand = [(k, v) for k, v in inner.items() if (k.split('|')[0] == fam or (fam == 'any-trained' and k.split('|')[0] in ('Q-greedy', 'Q-softmax', 'Q-gate', 'PG-sampled', 'PG-greedy')))
                        and v[0] >= tgt + MARGIN]
                if not cand:  # nothing clears target + margin on the training half: take the most accurate configuration of the family
                    cand = [(k, v) for k, v in inner.items() if (k.split('|')[0] == fam or (fam == 'any-trained' and k.split('|')[0] in ('Q-greedy', 'Q-softmax', 'Q-gate', 'PG-sampled', 'PG-greedy')))]
                    if cand: ch[f'{fam}@{tgt_name}'] = max(cand, key=lambda kv: (kv[1][0], -kv[1][1]))[0]
                    continue
                ch[f'{fam}@{tgt_name}'] = min(cand, key=lambda kv: kv[1][1])[0]
        choice[f] = dict(choice=ch, inner={k: [round(v[0], 2), round(v[1], 1)] for k, v in inner.items()}, o70_train=o70_tr, v60_train=v60_tr)
        full = grid_eval(tr, te)
        for k, (ok, c) in full.items():
            for r, a, b in zip(te, ok, c): oof.setdefault(k, {})[r['key']] = (float(a), float(b))
        for sel, k in ch.items():
            for r, a, b in zip(te, *full[k]): oof.setdefault('SEL:' + sel, {})[r['key']] = (float(a), float(b))
        print('fold', f, 'done', round(time.time() - t0), ch, flush=True)
    keys = [r['key'] for r in rows]
    def summ(d):
        ks = [k for k in keys if k in d]
        acc = 100 * np.mean([d[k][0] for k in ks]); tok = np.mean([d[k][1] for k in ks])
        o = 100 * np.mean([O70[k][0] for k in ks]); ot = np.mean([O70[k][1] for k in ks])
        cells = {}
        for k in ks:
            c = cells.setdefault((k[0], k[2]), [0, 0.0, 0.0, 0.0, 0.0]); c[0] += 1; c[1] += d[k][0]; c[2] += O70[k][0]; c[3] += d[k][1]; c[4] += O70[k][1]
        cl = [(100 * (c[1] - c[2]) / c[0], 100 * (1 - c[3] / c[4])) for c in cells.values()]
        return dict(n=len(ks), acc=acc, tok=tok, o70_acc=o, o70_tok=ot, delta=acc - o, saving=100 * (1 - tok / ot),
                    cells=sum(d_ >= 0.10 and s_ >= 50 for d_, s_ in cl), ncells=len(cl), worst=min(d_ for d_, _ in cl))
    S = {k: summ(v) for k, v in oof.items()}
    S['v60-ref'] = summ(V60)
    json.dump(dict(summary=S, choice=choice, perrow={k: {'|'.join(map(str, kk)): v for kk, v in d.items()} for k, d in oof.items() if k.startswith('SEL:') or k == 'v60-no-early-exit'}),
              open(outp, 'w'), indent=1, default=float)
    for k in sorted(S, key=lambda k: (not k.startswith('SEL:'), S[k]['tok'])):
        s = S[k]
        if k.startswith('SEL:') or k.startswith('fixed') or k.startswith('v60'):
            print(f"{k:34s} acc {s['acc']:.2f} tok {s['tok']:.0f} | vs O70 {s['delta']:+.2f}pp save {s['saving']:.1f}% cells {s['cells']}/{s['ncells']} worst {s['worst']:+.2f}")


if __name__ == '__main__':
    main()
