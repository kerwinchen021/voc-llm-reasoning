import os, sys, json, time, numpy as np
os.environ.setdefault('PCADIM','64')
sys.path.insert(0,'/root/w/v68')
import importlib.util
spec=importlib.util.spec_from_file_location('p','/root/w/v68/v68_policy.py'); P=importlib.util.module_from_spec(spec); spec.loader.exec_module(P)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
t0=time.time()
rows=P.load('/root/w/v68/res'); print('rows',len(rows),time.time()-t0,flush=True)
# per point dataset
X=[];yS=[];yF=[];fo=[];tt=[];nn=[]
for r in rows:
    n=r['n']
    if n==0: continue
    X.append(r['X']); yS.append(r['ok'][:n]); yF.append(np.full(n,r['ok'][n])); fo.append(np.full(n,P.fold(r['q']))); tt.append(np.arange(n)); nn.append(np.full(n,n))
X=np.vstack(X).astype(np.float32); yS=np.concatenate(yS); yF=np.concatenate(yF); fo=np.concatenate(fo); tt=np.concatenate(tt); nn=np.concatenate(nn)
print('points',X.shape, 'mean ok_exit',yS.mean(),'mean v60 final',yF.mean(),flush=True)
rs=np.random.RandomState(0)
res={}
for name,y in [('stop: ok if exit now',yS),('restart signal: will v60 final be right',yF)]:
    out={}
    for f in (0,1):
        tr=np.nonzero(fo!=f)[0]; te=np.nonzero(fo==f)[0]
        tr=rs.permutation(tr)[:150000]; te=rs.permutation(te)[:150000]
        sc=StandardScaler().fit(X[tr]); A=sc.transform(X[tr]); B=sc.transform(X[te])
        for mname,m in [('logistic',LogisticRegression(C=0.05,max_iter=2000)),
                        ('gboost',HistGradientBoostingClassifier(max_iter=300,learning_rate=0.08,max_leaf_nodes=63)),
                        ('mlp',MLPClassifier(hidden_layer_sizes=(256,128),alpha=1e-3,early_stopping=True,max_iter=60,random_state=0))]:
            m.fit(A,y[tr]); p=m.predict_proba(B)[:,1]
            out.setdefault(mname,[]).append(roc_auc_score(y[te],p))
            # AUC in early part (t<64)
            e=tt[te]<64
            out.setdefault(mname+'_early',[]).append(roc_auc_score(y[te][e],p[e]) if len(set(y[te][e]))>1 else float('nan'))
            print(name,f,mname,round(out[mname][-1],4),round(out[mname+'_early'][-1],4),round(time.time()-t0),flush=True)
    res[name]={k:float(np.mean(v)) for k,v in out.items()}
json.dump(res,open('/root/w/diag/diag1.json','w'),indent=1); print(json.dumps(res,indent=1))
