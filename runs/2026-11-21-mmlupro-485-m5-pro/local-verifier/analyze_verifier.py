import json, numpy as np
from collections import Counter
C={json.loads(l)['id']:json.loads(l) for l in open('candidates.jsonl')}
S={json.loads(l)['id']:json.loads(l)['scores'] for l in open('scores.jsonl')}
for key in ('mean','sum','first'):
    pair=[];sel=[];
    for q,r in C.items():
        sc=S[q]; cands=r['cands']
        for a,ca in cands.items():
            for b,cb in cands.items():
                if ca and not cb: pair.append(sc[a][key]>sc[b][key])
        sel.append(cands[max(cands,key=lambda a:sc[a][key])])
    print(f'{key:5s} pairwise {np.mean(pair):.3f} (n={len(pair)}) | pick-best-of-all-cands acc {np.mean(sel):.3f}')
# realistic: per seed, 2 samples (stop64 + restart), select by score vs single stop64 vs vote
for k in (('s103303/stop64',),('s103303/stop64','s103303/restart'),('s103303/stop64','s103303/restart','s103307/stop64'),('s103303/stop64','s103303/restart','s103307/stop64','s103307/restart')):
    acc_s,acc_v,acc_1,cost=[],[],[],[]
    for q,r in C.items():
        src={n:(a,c,co) for n,a,c,co in r['sources']}
        got=[src[n] for n in k if n in src]
        if len(got)<len(k): continue
        sc=S[q]; best=max(got,key=lambda x:sc[x[0]]['mean']); acc_s.append(best[1])
        cnt=Counter(x[0] for x in got); top=cnt.most_common(1)[0]
        acc_v.append(next(x[1] for x in got if x[0]==top[0]) if top[1]>1 else best[1]); acc_1.append(got[0][1]); cost.append(sum(x[2] for x in got))
    print(len(k),'samples | first',round(np.mean(acc_1),4),'| vote(tie->score)',round(np.mean(acc_v),4),'| score-select',round(np.mean(acc_s),4),'| tokens',round(np.mean(cost)), 'n',len(acc_s))
