# Does information from trial answers (paid VERIFY-type signals) raise AUC beyond free hidden-state features?
import os, sys, json, glob, time, numpy as np
sys.path.insert(0,'/root/w/v68')
import importlib.util
spec=importlib.util.spec_from_file_location('p','/root/w/v68/v68_policy.py'); P=importlib.util.module_from_spec(spec); spec.loader.exec_module(P)
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
t0=time.time()
rows=P.load('/root/w/v68/res')
raw=[]
for f in sorted(glob.glob('/root/w/v68/res/shard_*.jsonl')):
    for l in open(f):
        r=json.loads(l); raw.append((r['ans'],r['alp'],r['lp'],r['ent']))
X=[];E=[];yS=[];yF=[];fo=[];tt=[]
for r,(ans,alp,lp,ent) in zip(rows,raw):
    n=r['n']
    if n==0: continue
    ids={};a=[ids.setdefault(x,len(ids)) if x is not None else -1 for x in ans]; a=np.array(a)
    run=np.zeros(n); nd16=np.zeros(n); nd64=np.zeros(n); chg=np.zeros(n); frac=np.zeros(n)
    for t in range(n):
        run[t]=1 if t==0 or a[t]!=a[t-1] else run[t-1]+1
        w=a[max(0,t-15):t+1]; nd16[t]=len(set(w))
        w=a[max(0,t-63):t+1]; nd64[t]=len(set(w)); frac[t]=(w==a[t]).mean()
        chg[t]=0 if t==0 else float(a[t]!=a[t-1])
    al=np.array([x if x is not None else -5 for x in alp])
    E.append(np.c_[al,np.log1p(run),nd16,nd64,frac,chg,(a<0)])
    X.append(r['X']); yS.append(r['ok'][:n]); yF.append(np.full(n,r['ok'][n])); fo.append(np.full(n,P.fold(r['q']))); tt.append(np.arange(n))
X=np.vstack(X).astype(np.float32); E=np.vstack(E).astype(np.float32); yS=np.concatenate(yS); yF=np.concatenate(yF); fo=np.concatenate(fo)
rs=np.random.RandomState(0); res={}
for name,y in [('stop',yS),('final',yF)]:
    for fs,F in [('hidden',X),('trial-answer only',E),('hidden+trial',np.hstack([X,E]))]:
        a=[]
        for f in (0,1):
            tr=rs.permutation(np.nonzero(fo!=f)[0])[:150000]; te=rs.permutation(np.nonzero(fo==f)[0])[:150000]
            m=HistGradientBoostingClassifier(max_iter=300,learning_rate=0.08,max_leaf_nodes=63).fit(F[tr],y[tr])
            a.append(roc_auc_score(y[te],m.predict_proba(F[te])[:,1]))
        res[f'{name} | {fs}']=float(np.mean(a)); print(name,fs,round(np.mean(a),4),round(time.time()-t0),flush=True)
json.dump(res,open('/root/w/diag/diag2.json','w'),indent=1)
