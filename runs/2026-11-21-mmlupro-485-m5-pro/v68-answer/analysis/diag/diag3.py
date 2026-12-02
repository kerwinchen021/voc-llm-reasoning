# Value of an independent-sample VERIFY: agreement of the current forced answer with k independent samples (v63c 0.6B, think128, T=0.6)
import os, sys, json, glob, time, numpy as np, re
sys.path.insert(0,'/root/w/v68')
import importlib.util
spec=importlib.util.spec_from_file_location('p','/root/w/v68/v68_policy.py'); P=importlib.util.module_from_spec(spec); spec.loader.exec_module(P)
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
def norm(s):
    if s is None: return None
    s=s.strip().replace(' ','').replace('$','').replace(',','').rstrip('.')
    try: return str(round(float(eval(s,{},{})) if re.fullmatch(r'[-0-9./()*+]+',s) else float(s),6))
    except Exception: return s
S={}
for l in open('/root/w/v63c/results-partial/out/06b_L128/samples_T0.6.jsonl'):
    r=json.loads(l); S.setdefault(r['id'],[]).append(norm(r['boxed'] if r['boxed'] else r['forced']))
print('questions with samples',len(S))
rows=P.load('/root/w/v68/res')
raw=[]
for f in sorted(glob.glob('/root/w/v68/res/shard_*.jsonl')):
    for l in open(f): raw.append(json.loads(l)['ans'])
X=[];G=[];yS=[];yF=[];fo=[]
for r,ans in zip(rows,raw):
    n=r['n']
    if n==0 or r['q'] not in S: continue
    smp=S[r['q']]
    g=np.zeros((n,4))
    na=[norm(a) for a in ans]
    for t in range(n):
        g[t,0]=np.mean([s==na[t] for s in smp[:4]]); g[t,1]=np.mean([s==na[t] for s in smp[:8]])
    from collections import Counter
    c=Counter(smp[:8]).most_common(1)[0]; g[:,2]=c[1]/8; g[:,3]=[float(x==c[0]) for x in na]
    X.append(r['X']); G.append(g); yS.append(r['ok'][:n]); yF.append(np.full(n,r['ok'][n])); fo.append(np.full(n,P.fold(r['q'])))
X=np.vstack(X).astype(np.float32); G=np.vstack(G).astype(np.float32); yS=np.concatenate(yS); yF=np.concatenate(yF); fo=np.concatenate(fo)
rs=np.random.RandomState(0); res={}
for name,y in [('stop',yS),('final',yF)]:
    for fs,F in [('hidden',X),('agree k=4 only',G[:,[0]]),('agree k=8 only',G[:,[1,2,3]]),('hidden+agree k=4',np.hstack([X,G[:,[0]]])),('hidden+agree k=8',np.hstack([X,G]))]:
        a=[]
        for f in (0,1):
            tr=rs.permutation(np.nonzero(fo!=f)[0])[:150000]; te=rs.permutation(np.nonzero(fo==f)[0])[:150000]
            m=HistGradientBoostingClassifier(max_iter=300,learning_rate=0.08,max_leaf_nodes=63).fit(F[tr],y[tr])
            a.append(roc_auc_score(y[te],m.predict_proba(F[te])[:,1]))
        res[f'{name} | {fs}']=float(np.mean(a)); print(name,fs,round(np.mean(a),4),flush=True)
json.dump(res,open('/root/w/diag/diag3.json','w'),indent=1)
