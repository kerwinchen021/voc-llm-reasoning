"""Grouped nested controller selection with a serialized constant fallback."""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import KFold

from scripts.audit_compare_study import require
from scripts.repeated_pilot_model import arrays, fit_head, numeric, predict, targets


def fit_candidate(x, hidden, y, candidate):
    mode, alpha = candidate["mode"], candidate["alpha"]
    if mode == "constant":
        return dict(mode=mode, alpha=alpha, mean=y.mean(0).tolist())
    if mode in ("numeric", "semantic"):
        return fit_head(x, hidden, y, mode, alpha)
    head = dict(mode=mode, alpha=alpha, hidden_mean=hidden.mean(0).tolist(),
                hidden_scale=np.maximum(hidden.std(0),.05).tolist(),
                numeric_mean=x.mean(0).tolist(), numeric_scale=np.maximum(x.std(0),.05).tolist())
    design = full_design(head, x, hidden)
    center, target = design.mean(0), y.mean(0)
    z = design-center
    dual = np.linalg.solve(z@z.T+alpha*np.eye(len(z)), y-target)
    coefficient = z.T@dual
    head.update(coef=coefficient.tolist(), intercept=(target-center@coefficient).tolist())
    return head


def full_design(head, x, hidden):
    z = np.clip((hidden-head["hidden_mean"])/head["hidden_scale"],-6,6)/np.sqrt(hidden.shape[1])
    if head["mode"] == "full_hidden_numeric":
        num = np.clip((x-head["numeric_mean"])/head["numeric_scale"],-6,6)/np.sqrt(x.shape[1])
        z = np.column_stack((z,num))/np.sqrt(2)
    return z


def predict_candidate(head, x, hidden):
    if head["mode"] in ("numeric", "semantic"):
        out = predict(head,x,hidden)
        return out["gain"], out["tokens"]
    raw = (np.tile(head["mean"],(len(x),1)) if head["mode"]=="constant" else
           full_design(head,x,hidden)@np.asarray(head["coef"])+head["intercept"])
    joint = np.maximum(raw[:,1:9].reshape(-1,2,4),0)
    sums = joint.sum(2,keepdims=True)
    joint = np.divide(joint,sums,out=np.full_like(joint,.25),where=sums>1e-12)
    return np.column_stack((np.zeros(len(raw)),joint[:,:,1]-joint[:,:,2])), np.maximum(raw[:,9:12]*1024,1)


def choices(gain, cost, rows, price):
    out = np.argmax(gain-price*(cost-cost[:,:1])/1024,axis=1)
    out[np.asarray([r["prefix_finish"]!="length" for r in rows])] = 0
    return out


def metrics(correct, tokens, gain, cost, actions, price):
    q = correct[np.arange(len(actions)),:,actions].mean(1)
    t = tokens[np.arange(len(actions)),:,actions].mean(1)
    truth = correct.mean(1)-correct.mean(1)[:,:1]
    return dict(gain_mse=float(np.mean((gain[:,1:]-truth[:,1:])**2)),
                cost_mae=float(np.mean(np.abs(cost-tokens.mean(1)))), accuracy=float(q.mean()),
                full_tokens=float(t.mean()),utility=float((q-price*t/1024).mean()),
                question_accuracy=q.tolist(),question_tokens=t.tolist(),choices=actions.tolist())


def select(x, hidden, y, truth, config, seed, folds):
    split = list(KFold(folds,shuffle=True,random_state=seed).split(x))
    scores = []
    for candidate in config["candidates"]:
        out = np.zeros_like(truth)
        for train, hold in split:
            head = fit_candidate(x[train],hidden[train],y[train],candidate)
            out[hold] = predict_candidate(head,x[hold],hidden[hold])[0]
        scores.append(dict(**candidate,gain_mse=float(np.mean((out[:,1:]-truth[:,1:])**2))))
    chosen = min(scores,key=lambda s:(s["gain_mse"],s["mode"]!="constant",s["mode"],s["alpha"]))
    return {k:chosen[k] for k in ("mode","alpha")}, scores


def train(rows, hidden, gold, config):
    x = numeric(rows); correct,tokens=arrays(rows,gold); y=targets(correct,tokens)
    truth=correct.mean(1)-correct.mean(1)[:,:1]
    predictions = {name:(np.zeros_like(truth),np.zeros_like(tokens.mean(1))) for name in ("selected","constant")}
    folds=[]; constant=dict(mode="constant",alpha=0.)
    for fold,(fit,hold) in enumerate(KFold(config["outer_folds"],shuffle=True,random_state=config["cv_seed"]).split(rows)):
        chosen,scores=select(x[fit],hidden[fit],y[fit],truth[fit],config,config["cv_seed"]+fold+1,config["inner_folds"])
        for name,candidate in (("selected",chosen),("constant",constant)):
            head=fit_candidate(x[fit],hidden[fit],y[fit],candidate)
            gain,cost=predict_candidate(head,x[hold],hidden[hold])
            predictions[name][0][hold]=gain; predictions[name][1][hold]=cost
        folds.append(dict(fold=fold,chosen=chosen,candidates=scores,fit_ids=[rows[i]["id"] for i in fit],hold_ids=[rows[i]["id"] for i in hold]))
    cv={name:metrics(correct,tokens,g,c,choices(g,c,rows,config["fixed_price"]),config["fixed_price"])
        for name,(g,c) in predictions.items()}
    chosen,scores=select(x,hidden,y,truth,config,config["cv_seed"],config["outer_folds"])
    heads={name:fit_candidate(x,hidden,y,candidate) for name,candidate in (("selected",chosen),("constant",constant))}
    improve=1-cv["selected"]["gain_mse"]/cv["constant"]["gain_mse"]
    utility=cv["selected"]["utility"]-cv["constant"]["utility"]
    return dict(heads=heads,chosen=chosen,training_ids=[r["id"] for r in rows],cv=cv,folds=folds,candidates=scores,
                cv_relative_gain_mse_improvement=improve,cv_utility_delta=utility,
                training_gate_passed=bool(improve>=config["gate"]["minimum_cv_gain_mse_improvement"] and utility>0),
                validation_labels_read=False,validation_outcomes_read=False,fixed_price=config["fixed_price"])


def decisions(model,rows,hidden):
    x=numeric(rows); outputs={}
    for name,head in model["heads"].items():
        gain,cost=predict_candidate(head,x,hidden)
        outputs[name]=dict(gain=gain.tolist(),tokens=cost.tolist(),choices=choices(gain,cost,rows,model["fixed_price"]).tolist())
    fixed=np.full(len(rows),2,dtype=int)
    fixed[np.array([r["prefix_finish"]!="length" for r in rows])]=0
    outputs["fixed384"]=dict(choices=fixed.tolist())
    return dict(ids=[r["id"] for r in rows],policies=outputs)
