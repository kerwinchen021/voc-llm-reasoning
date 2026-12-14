"""Nested training-only selection of fixed causal trajectory representations."""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import KFold

from scripts.repeated_pilot_model import numeric, targets
from scripts.signal_scale_model import choices, fit_candidate, metrics, predict_candidate

REPRESENTATIONS = {"last":[0], "mean":[1], "last_mean":[0,1], "trajectory":[1,2,3,4]}


def representation(features, name):
    return features[:,REPRESENTATIONS.get(name,[0]),:].reshape(len(features),-1)


def fit(x, features, y, candidate):
    mode = "constant" if candidate["representation"] == "constant" else "full_hidden_numeric"
    head = fit_candidate(x, representation(features,candidate["representation"]), y,
                         dict(mode=mode,alpha=candidate["alpha"]))
    return dict(representation=candidate["representation"], head=head)


def predict(head, x, features):
    return predict_candidate(head["head"],x,representation(features,head["representation"]))


def select(x, features, y, truth, candidates, seed, folds):
    scores=[]
    for c in candidates:
        out=np.zeros_like(truth)
        for train,hold in KFold(folds,shuffle=True,random_state=seed).split(x):
            out[hold]=predict(fit(x[train],features[train],y[train],c),x[hold],features[hold])[0]
        scores.append(dict(**c,gain_mse=float(np.mean((out[:,1:]-truth[:,1:])**2))))
    c=min(scores,key=lambda a:(a["gain_mse"],a["representation"]!="constant",a["representation"],a["alpha"]))
    return {k:c[k] for k in ("representation","alpha")},scores


def train(rows, features, correct, tokens, protocol):
    x=numeric(rows); y=targets(correct,tokens); truth=correct.mean(1)-correct.mean(1)[:,:1]
    oof={k:(np.zeros_like(truth),np.zeros_like(truth)) for k in ("selected","constant")}
    constant=dict(representation="constant",alpha=0.); folds=[];price=protocol["fixed_price"]
    for f,(fitidx,hold) in enumerate(KFold(6,shuffle=True,random_state=20261116).split(x)):
        candidate,scores=select(x[fitidx],features[fitidx],y[fitidx],truth[fitidx],protocol["candidates"],20261117+f,4)
        for name,c in (("selected",candidate),("constant",constant)):
            gain,cost=predict(fit(x[fitidx],features[fitidx],y[fitidx],c),x[hold],features[hold])
            oof[name][0][hold]=gain;oof[name][1][hold]=cost
        folds.append(dict(fold=f,chosen=candidate,candidates=scores,train_ids=[rows[i]["id"] for i in fitidx],hold_ids=[rows[i]["id"] for i in hold]))
    cv={name:metrics(correct,tokens,g,t,choices(g,t,rows,price),price) for name,(g,t) in oof.items()}
    candidate,scores=select(x,features,y,truth,protocol["candidates"],20261116,6)
    improvement=1-cv["selected"]["gain_mse"]/cv["constant"]["gain_mse"]
    delta=cv["selected"]["utility"]-cv["constant"]["utility"]
    return dict(head=fit(x,features,y,candidate),chosen=candidate,candidates=scores,folds=folds,cv=cv,
        cv_relative_gain_mse_improvement=improvement,cv_utility_delta=delta,
        training_gate_passed=bool(improvement>=.05 and delta>0),validation_used=False)
