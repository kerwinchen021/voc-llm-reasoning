import importlib.util, numpy as np, hashlib
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
spec = importlib.util.spec_from_file_location('va', 'v66/v66_analyze.py'); va = importlib.util.module_from_spec(spec); spec.loader.exec_module(va)
T = va.load('v66/res'); qs = sorted({q for q, k in T})
def auc(p, y):
    o = np.argsort(p); r = np.empty(len(p)); r[o] = np.arange(1, len(p) + 1); n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / max(1, n1 * n0)
for feat in ('free', 'ans'):
    for name, mk in (('logistic', lambda: LogisticRegression(C=0.05, max_iter=1000)),
                     ('mlp64', lambda: MLPClassifier(hidden_layer_sizes=(64,), alpha=1e-2, max_iter=60, early_stopping=True, random_state=0))):
        A = []; L = []
        for f in (0, 1):
            tr = [(q, k) for q in qs if va.fold(q) != f for k in (0, 1) if (q, k) in T]; te = [(q, k) for q in qs if va.fold(q) == f for k in (0, 1) if (q, k) in T]
            X = np.vstack([T[k][feat] for k in tr]); y = np.concatenate([T[k]['ok'] for k in tr]); sc = StandardScaler().fit(X)
            idx = np.random.RandomState(0).permutation(len(y))[:60000]; m = mk().fit(sc.transform(X[idx]), y[idx])
            Xt = np.vstack([T[k][feat] for k in te]); yt = np.concatenate([T[k]['ok'] for k in te]); p = m.predict_proba(sc.transform(Xt))[:, 1]
            A.append(auc(p, yt)); L.append(-np.mean(yt * np.log(p + 1e-9) + (1 - yt) * np.log(1 - p + 1e-9)))
        print(feat, name, 'AUC %.3f  logloss %.3f' % (np.mean(A), np.mean(L)), flush=True)
