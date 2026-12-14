"""Which signals discriminate? AUC of single features at each decision point for
(a) correct if stopped now, (b) gain from continuing = final_ok - stop_ok, per panel."""
import sys, json, collections
import numpy as np
from sklearn.metrics import roc_auc_score
sys.argv=[sys.argv[0]]
import analyze_signals as A
T = A.trajectories('.', ['cohort477.jsonl','cohort623.jsonl'])
ARCH = ['t/1024','is_state','action_STOP','ro_margin','ro_maxp','ro_entropy','ro_stable']
SIG = [f'{s}_{w}' for w in (32,128) for s in ('lp_mean','lp_min','ent_mean','frac_ent>1','gap_mean')] + ['lp_mean_all','ent_mean_all']
NAMES = ARCH + SIG
out = {}
for panel in ('mmlupro477','tabmwp623'):
    rows = collections.defaultdict(list)
    for t in T:
        if t['panel']!=panel: continue
        for p in t['points']:
            key = 'state' if p['name']=='state' else ('a0-64' if int(p['name'][1:])<=64 else 'a128-256' if int(p['name'][1:])<=256 else 'a384+')
            rows[key].append((p['arch']+p['sig'], p['stop_ok'], t['final_ok']))
    res = {}
    for key, R in sorted(rows.items()):
        X = np.array([r[0] for r in R]); ys = np.array([r[1] for r in R]); ye = np.array([r[2] for r in R])
        gain = (ye > ys).astype(int)   # continuing would turn wrong into right
        def auc(y, x):
            try: a = roc_auc_score(y, x); return round(max(a, 1-a), 3)
            except ValueError: return None
        res[key] = dict(n=len(R), stop_acc=round(ys.mean(),3), final_acc=round(ye.mean(),3), gain_rate=round(gain.mean(),3),
                        top_stop=sorted(((auc(ys, X[:,i]), NAMES[i]) for i in range(X.shape[1]) if auc(ys,X[:,i])), reverse=True)[:5],
                        top_gain=sorted(((auc(gain, X[:,i]), NAMES[i]) for i in range(X.shape[1]) if auc(gain,X[:,i])), reverse=True)[:5])
    out[panel] = res
print(json.dumps(out, indent=1, ensure_ascii=False))
json.dump(out, open('FEATURES.json','w'), indent=1)
