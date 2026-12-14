"""Train the final v68 two-action controller (PG-greedy) on ALL 4,400 development trajectories and export its weights.
Three operating modes = three utility prices lambda (accuracy-first 0.05, balanced 0.2, token-first 0.4).
The paper's numbers are the cross-fitted (out-of-fold) ones from v68_policy.py; this export is for deployment.
Usage: PCADIM=64 python export_policy.py RES_DIR TRAIN_EVAL_OUT.json ../model/voc_v68_controller.npz"""
import os, sys, json, importlib.util, numpy as np
os.environ.setdefault('PCADIM', '64')
here = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('p', os.path.join(here, 'train_eval.py')); P0 = importlib.util.module_from_spec(spec); spec.loader.exec_module(P0)
if len(sys.argv) != 4:
    sys.exit('usage: PCADIM=64 python export_policy.py RES_DIR TRAIN_EVAL_OUT.json OUT.npz')
res, summ, outp = sys.argv[1:4]
if not outp.endswith('.npz'):
    sys.exit(f'export_policy.py: error: OUT must end with .npz (the .json metadata is written next to it), got {outp}')
if not os.path.isfile(summ):
    sys.exit(f'export_policy.py: error: {summ} not found (run train_eval.py first)')
_S = json.load(open(summ)).get('summary', {})
_missing = [f'PG-greedy|{l}' for l in (0.05, 0.2, 0.4) if f'PG-greedy|{l}' not in _S]
if _missing:
    sys.exit(f'export_policy.py: error: {summ} lacks {_missing}; run train_eval.py with LAMS containing 0.05 0.2 0.4')
rows = P0.load(res); print('rows', len(rows), flush=True)
model = P0.Model(rows); B, Z = model.B, model.Z
Pr = B.rollseg(model.ps.predict_proba(Z)[:, 1])
MODES = {'accuracy_first': 0.05, 'balanced': 0.2, 'token_first': 0.4}
thetas = {}
for mode, lam in MODES.items():
    R = B.ok - lam * B.cost / 1024
    Xp = np.c_[Z, Pr, np.ones(B.N)]; th = np.zeros(Xp.shape[1]); th[-1] = -np.log(np.mean(B.len)); m1 = np.zeros_like(th); v1 = np.zeros_like(th)
    for it in range(300):
        s = 1 / (1 + np.exp(-np.clip(Xp @ th, -50, 50)))
        G = (B.grad_s(s, R) * s * (1 - s)) @ Xp / len(B.rows) - 1e-3 * np.r_[th[:-1], 0]
        m1 = .9 * m1 + .1 * G; v1 = .999 * v1 + .001 * G * G; th += .05 * (m1 / (1 - .9 ** (it + 1))) / (np.sqrt(v1 / (1 - .999 ** (it + 1))) + 1e-8)
    s = (Xp @ th > 0).astype(float); acc, tok = B.evaluate(s)
    thetas[mode] = th; print(mode, lam, 'in-sample acc %.2f tok %.1f' % (100 * acc, tok), flush=True)
    del Xp
S = json.load(open(summ))['summary']
oof = {m: {k: round(float(S[f'PG-greedy|{lam}'][k]), 2) for k in ('acc', 'tok', 'delta', 'saving', 'o70_acc', 'o70_tok')} for m, lam in MODES.items()}
np.savez(outp, scaler_mean=model.sc.mean_, scaler_scale=model.sc.scale_, stop_coef=model.ps.coef_[0], stop_intercept=model.ps.intercept_,
         **{f'pg_theta_{m}': t for m, t in thetas.items()})
meta = dict(model='Qwen/Qwen3-0.6B', revision='c1899de289a04d12100db370d81485cdf75e47ca', dtype='float16', layers=[14, 21], pca_dim=64,
            think_tokens=64, answer_cap=512, nudge='\n\nFinal numerical answer: \\boxed{', exit_max_tokens=16, roll_window=16,
            feature_order=['pca(h14)[64]', 'pca(h21)[64]', 'pos=t/512', 'roll16(lp_prev)', 'roll16(ent_prev)', 'roll64(lp_prev)', 'roll64(ent_prev)', 'think_len/64'],
            policy='exit at token t iff pg_theta . [z_t, rollmean16(p_stop)_t, 1] > 0, z_t = (x_t - scaler_mean) / scaler_scale, p_stop = sigmoid(stop_coef . z + stop_intercept)',
            modes={m: dict(lam=l, dev_out_of_fold=oof[m]) for m, l in MODES.items()}, train_rows=len(rows))
json.dump(meta, open(outp.replace('.npz', '.json'), 'w'), indent=1, ensure_ascii=False)
print(json.dumps(meta['modes'], indent=1))
